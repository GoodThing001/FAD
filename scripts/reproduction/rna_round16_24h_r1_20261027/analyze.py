"""Frozen paired statistics, simultaneous group intervals and complete outputs."""
import io,json,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from .formal_fixed import ROOT,OUT,DEV,CFG,write
from .audit_arrays import independent_metrics


def analyze(fully_audited):
    p=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'));m=pd.read_csv(OUT/'all_metrics_per_seed.csv')
    outer=m[m.stage!='inner'].copy();outer.to_csv(OUT/'all_outer_per_seed.csv',index=False)
    recipes=pd.read_csv(OUT/'recipes.csv').fillna('');families=dict(zip(recipes.recipe_id,recipes.family));candidates=[r for r in recipes.recipe_id if r!='T0']+['TF','A0']
    measures=['spearman','top10_recall','best10_regret','mae','rmse'];summary=[];paired=[];rng=np.random.default_rng(202610271616)
    for phase,seeds in [('random',p['random_seeds']),('group',p['group_seeds'])]:
        base=outer[(outer.phase==phase)&(outer.unit=='T0')].set_index('seed');draw=rng.integers(0,30,(20000,30))
        complete_effects=[];effect_keys=[]
        for unit in candidates:
            candidate=outer[(outer.phase==phase)&(outer.unit==unit)].set_index('seed');shared=sorted(set(candidate.index)&set(base.index))
            family=families.get(unit,'workflow');ident=bool(candidate.loc[shared,'identifiable'].all()) if shared else False
            for metric in measures:
                d=(candidate.loc[shared,metric]-base.loc[shared,metric]).to_numpy(float) if shared else np.array([])
                mask=np.ones(len(d),dtype=bool) if unit in ['TF','A0'] else candidate.loc[shared,'identifiable'].to_numpy(bool)
                valid=d[mask];estimable=len(valid)>0
                confidence=1-.05/3 if unit in ['TF','A0'] else .95
                ci=[None,None]
                if len(valid)==30:
                    boots=valid[draw].mean(1);alpha=1-confidence;ci=np.quantile(boots,[alpha/2,1-alpha/2]).tolist()
                row={'phase':phase,'unit':unit,'family':family,'metric':metric,'pipeline_pairs':len(d),
                     'identifiable_pairs':len(valid),
                     'candidate_mean':float(candidate.loc[shared,metric].mean()) if shared else None,
                     'baseline_mean':float(base.loc[shared,metric].mean()) if shared else None,
                     'mean_paired_delta':float(valid.mean()) if estimable else None,
                     'median_paired_delta':float(np.median(valid)) if estimable else None,
                     'CI_confidence':confidence,'CI_lower':ci[0],'CI_upper':ci[1],
                     'wins':int((valid>1e-12).sum()) if estimable else None,'ties':int((abs(valid)<=1e-12).sum()) if estimable else None,
                     'losses':int((valid< -1e-12).sum()) if estimable else None,
                     'status':'INCOMPLETE' if len(d)<30 else 'ESTIMATED_30_PAIRED' if len(valid)==30 else 'UNIDENTIFIABLE_IDENTICAL_PIPELINE' if not estimable else 'PARTIAL_IDENTIFIABILITY',
                     'sign_direction':'candidate minus T0; regret/error positive is worse'}
                summary.append(row)
                for seed,delta,validrow in zip(shared,d,mask):paired.append({'phase':phase,'seed':seed,'unit':unit,'family':family,'metric':metric,'delta':float(delta) if validrow else None,'pipeline_verified':True,'contribution_identifiable':bool(validrow)})
                if metric=='spearman' and family!='workflow' and len(valid)==30:complete_effects.append(valid);effect_keys.append(len(summary)-1)
        if complete_effects:
            matrix=np.column_stack(complete_effects);mean=matrix.mean(0);se=matrix.std(0,ddof=1)/np.sqrt(30);active=se>1e-15
            if active.any():
                maximum=[]
                for start in range(0,20000,500):
                    sample=matrix[draw[start:start+500]].mean(1)
                    maximum.extend(np.max(abs((sample[:,active]-mean[active])/se[active]),axis=1).tolist())
                quantile=float(np.quantile(maximum,.95))
            else:quantile=None
            for j,key in enumerate(effect_keys):
                row=summary[key];row['simultaneous_family']='all reduced non-workflow Spearman comparisons within '+phase
                row['simultaneous_CI_lower']=float(mean[j]-quantile*se[j]) if active[j] else float(mean[j])
                row['simultaneous_CI_upper']=float(mean[j]+quantile*se[j]) if active[j] else float(mean[j])
                row['empirical_zero_variance']=bool(not active[j])
                row['stable_sign']='positive' if active[j] and row['simultaneous_CI_lower']>0 else 'negative' if active[j] and row['simultaneous_CI_upper']<0 else 'not_established'
    paired=pd.DataFrame(paired);summary=pd.DataFrame(summary);summary.to_csv(OUT/'paired_summary.csv',index=False);paired.to_csv(OUT/'paired_per_seed.csv',index=False)
    summary[summary.family=='group_add'].to_csv(OUT/'group_increment_summary.csv',index=False);paired[paired.family=='group_add'].to_csv(OUT/'group_increment_per_seed.csv',index=False)
    means=outer.groupby(['phase','unit'])[measures].agg(['mean','count']);means.to_csv(OUT/'mean_metrics.csv')
    effects=outer[outer.unit.isin(['T0','TF','A0'])];effects.to_csv(OUT/'three_arm_per_seed.csv',index=False)
    sel=pd.read_csv(OUT/'feature_selection_per_split.csv');frequency=[]
    if len(sel):
        for phase in ['random','group']:
            part=sel[sel.phase==phase];counts={}
            for value in part.selected_groups.fillna(''):
                for group in str(value).split('|'):
                    if group:counts[group]=counts.get(group,0)+1
            frequency.extend({'phase':phase,'group':g,'selected_splits':n,'evaluated_splits':len(part)} for g,n in counts.items())
    pd.DataFrame(frequency,columns=['phase','group','selected_splits','evaluated_splits']).to_csv(OUT/'selection_frequency.csv',index=False)
    distance=[]
    for folder in sorted((DEV/'seeds').glob('*')):
        if not (folder/'split.json').exists():continue
        sp=json.loads((folder/'split.json').read_text());seed=int(folder.name);phase=sp['phase'];ix=np.array(sp['test']);truth=np.array(sp['truth']);dist=np.array(sp['min_train_hamming'])
        db=sqlite3.connect(folder/'predictions.sqlite')
        for unit,stage,state,blob in db.execute('SELECT unit,stage,state,prediction FROM units'):
            if stage=='inner' or state not in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE','INHERITED_IDENTICAL_RECIPE']:continue
            prediction=np.load(io.BytesIO(blob))['prediction']
            for name,mask in [('1',dist==1),('2',dist==2),('>=3',dist>=3)]:
                row={'phase':phase,'seed':seed,'unit':unit,'distance':name,'n_test':int(mask.sum())}
                if mask.sum()>=20:row.update(independent_metrics(truth[mask],prediction[mask],ix[mask]))
                distance.append(row)
        db.close()
    distance=pd.DataFrame(distance);distance.to_csv(OUT/'distance_per_seed.csv',index=False)
    if len(distance):distance.groupby(['phase','unit','distance']).agg(n_test=('n_test','mean'),spearman=('spearman','mean'),valid_seeds=('spearman','count'),top10_recall=('top10_recall','mean'),best10_regret=('best10_regret','mean')).to_csv(OUT/'distance_summary.csv')
    def value(arm,phase,metric,key):
        z=summary[(summary.unit==arm)&(summary.phase==phase)&(summary.metric==metric)]
        return None if not len(z) or pd.isna(z.iloc[0].get(key)) else float(z.iloc[0][key])
    decisions={};coldfile=OUT/'cost/cold_cost_per_seed.csv';endfile=OUT/'cost/end_to_end.csv'
    cold=pd.read_csv(coldfile) if coldfile.exists() else None;end=pd.read_csv(endfile) if endfile.exists() else None
    for arm in ['TF','A0']:
        wins=value(arm,'random','spearman','wins')
        tests={'random_spearman_delta':value(arm,'random','spearman','mean_paired_delta'),
              'primary_corrected_lower':value(arm,'random','spearman','CI_lower'),
              'random_win_fraction':None if wins is None else wins/30,
              'random_top10_delta':value(arm,'random','top10_recall','mean_paired_delta'),
              'random_regret_increase':value(arm,'random','best10_regret','mean_paired_delta'),
              'group_spearman_delta':value(arm,'group','spearman','mean_paired_delta'),
              'group_top10_delta':value(arm,'group','top10_recall','mean_paired_delta'),
              'group_regret_increase':value(arm,'group','best10_regret','mean_paired_delta')}
        criteria={'random_spearman_delta':(.005,'min'),'primary_corrected_lower':(0.,'strict_min'),'random_win_fraction':(.6,'min'),
                  'random_top10_delta':(-.01,'min'),'random_regret_increase':(.5,'max'),'group_spearman_delta':(-.01,'min'),
                  'group_top10_delta':(-.02,'min'),'group_regret_increase':(1.,'max')}
        passes={}
        for k,(threshold,kind) in criteria.items():
            v=tests[k];passes[k]=None if v is None else bool(v>threshold if kind=='strict_min' else v>=threshold if kind=='min' else v<=threshold)
        ratio=None if cold is None else float(cold[cold.arm==arm].cold_ratio_to_T0.median())
        one=None if end is None else float(end[(end.arm==arm)&(end.n_query==1)].full_end_to_end_seconds.max())
        batch=None if end is None else float(end[(end.arm==arm)&(end.n_query==401)].full_end_to_end_seconds.max())
        passes.update(cold_cost=None if ratio is None else ratio<=50,E2E_one=None if one is None else one<=60,E2E_401=None if batch is None else batch<=60,integrity=bool(fully_audited))
        allpass=all(v is True for v in passes.values());mean=value(arm,'random','spearman','candidate_mean')
        decisions[arm]={'values':tests,'criteria_pass':passes,'cold_ratio_median':ratio,'E2E_one_max_seconds':one,'E2E_401_max_seconds':batch,
                        'effective_development_gain':allpass,'random_mean_spearman':mean,
                        'confirmation_eligible':allpass and mean is not None and mean>=.60,'confirmation_started':False}
    write(OUT/'stage_decision.json',{'status':'COMPLETE_REDUCED_SCOPE' if fully_audited else 'NOT_COMPLETE_REDUCED_SCOPE',
          'reduced_scope_complete':bool(fully_audited),'original_full_column_scope_complete':False,
          'deferred':'all individual added columns, full-background group drops, individual P12 column drops, AF',
          'candidate_decisions':decisions,'same_table_repeated_splits_not_external_validation':True,'new_true_GBSA_calculations':0,'monitor_created':False})
    return summary
