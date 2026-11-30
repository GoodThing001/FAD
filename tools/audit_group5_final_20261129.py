"""Recompute held-out metrics and split integrity from saved predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/group5_final_20261129'


def main():
    data = pd.read_csv(ROOT/'data/prepared/fad_5744_group5_20261129/dataset.csv')
    all_y = data.gbsa.to_numpy(float)
    all_ids = data.candidate_id.to_numpy(str)
    sources = data.source.to_numpy(str)
    specs = json.loads((OUT/'shared_splits.json').read_text(encoding='utf-8'))
    values, diagnostics, max_difference = [], [], 0.
    positions=[115,116,117,118,119,133,134,135,136,137,138,139]
    codes=np.array([[list('ACGU').index(s[p-1]) for p in positions] for s in data.Sequence])
    A=data.Sequence.str[114:119].to_numpy(str)
    for spec in specs:
        key = f"{spec['task']}_{spec['seed']}_{spec['arm']}"
        with np.load(OUT/'cells'/(key+'.npz'),allow_pickle=False) as z:
            train, test = z['train'],z['test']
            assert np.array_equal(train,spec['train']) and np.array_equal(test,spec['test'])
            assert not np.intersect1d(train,test).size
            assert np.array_equal(z['truth'],all_y[test]) and np.array_equal(z['candidate_id'].astype(str),all_ids[test])
            if spec['task']=='old_same_budget':
                tr,te = train_test_split(np.arange(2004),test_size=.2,random_state=spec['seed'])
                assert np.array_equal(test,te) and np.array_equal(train[:1603],tr)
                if spec['arm'] in ['uniform_900','matched_900']:
                    assert len(train)==2503 and len(train[1603:])==900
                distance=[]
                for start in range(0,len(test),64):
                    distance.extend((codes[test[start:start+64],None]!=codes[train][None]).sum(axis=2).min(axis=1).tolist())
                additional=train[1603:]
                diagnostics.append(dict(seed=spec['seed'],arm=spec['arm'],new_label_count=len(additional),
                    old_A_fraction=float(np.isin(A[additional],A[tr]).mean()) if len(additional) else None,
                    mean_query_nearest_distance=float(np.mean(distance)),
                    **{'donor_'+s:int((sources[additional]==s).sum()) for s in ['N','S','R','G5']}))
            if spec['task']=='pooled_bridge':
                assert len(test)==508 and not np.any(sources[test]=='G5')
                assert len(train)==(2875 if spec['arm']=='base_3383' else 5236)
            for rule in ['mean','median']:
                for scope in ['all',*sorted(set(sources[test]))]:
                    selected = np.ones(len(test),dtype=bool) if scope=='all' else sources[test]==scope
                    y,p,ids = all_y[test][selected],z[rule][selected],all_ids[test][selected]
                    if len(y)<3:
                        continue
                    assert np.isfinite(p).all()
                    pred_order, true_order = np.lexsort((ids,p)),np.lexsort((ids,y))
                    k = int(np.ceil(len(y)*.1))
                    batch = min(20,len(y))
                    hits = len(set(pred_order[:batch])&set(true_order[:k]))
                    error = p-y
                    row=dict(task=spec['task'],seed=spec['seed'],arm=spec['arm'],scope=scope,rule=rule,
                        test_rows=len(y),batch_rows=batch,
                        spearman=float(pearsonr(rankdata(y),rankdata(p)).statistic),
                        pearson=float(pearsonr(y,p).statistic),kendall_tau=float(kendalltau(y,p).statistic),
                        MAE=float(np.abs(error).mean()),RMSE=float(np.sqrt((error**2).mean())),
                        R2=float(1-(error**2).sum()/((y-y.mean())**2).sum()),
                        top10_recall=len(set(pred_order[:k])&set(true_order[:k]))/k,
                        hits20=hits,precision20=hits/batch,enrichment20=(hits/batch)/(k/len(y)),
                        random_expected_hits20=batch*k/len(y),
                        best10_regret=float(y[pred_order[:10]].min()-y.min()),
                        top20_true_gbsa_mean=float(y[pred_order[:batch]].mean()))
                    values.append(row)
    frame = pd.DataFrame(values)
    recorded = pd.read_csv(OUT/'metrics_by_source.csv')
    keys=['task','seed','arm','scope','rule']
    merged=frame.merge(recorded,on=keys,suffixes=('_audit','_run'),validate='one_to_one')
    assert len(merged)==len(frame)==len(recorded)
    for name in ['spearman','pearson','kendall_tau','MAE','RMSE','R2','top10_recall',
                 'hits20','precision20','enrichment20','best10_regret','top20_true_gbsa_mean']:
        difference=np.abs(merged[name+'_audit']-merged[name+'_run']).max()
        max_difference=max(max_difference,float(difference))
        assert difference<1e-10,(name,difference)
    frame.to_csv(OUT/'audited_metrics_by_source.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'replay_design_diagnostics.csv',index=False)
    comparisons=pd.read_csv(OUT/'paired_comparisons.csv')
    lower_better=['MAE','RMSE','best10_regret','top20_true_gbsa_mean']
    for ix,row in comparisons.iterrows():
        arm,control=row['comparison'].split('-')
        left=frame[(frame.task==row.task)&(frame.arm==arm)&(frame.scope=='all')&(frame.rule=='mean')].set_index('seed')
        right=frame[(frame.task==row.task)&(frame.arm==control)&(frame.scope=='all')&(frame.rule=='mean')].set_index('seed')
        difference=left[row.metric]-right[row.metric]
        assert abs(difference.mean()-row['mean'])<1e-10
        favourable=-difference if row.metric in lower_better else difference
        comparisons.loc[ix,'wins']=int((favourable>1e-12).sum())
        comparisons.loc[ix,'ties']=int((np.abs(favourable)<=1e-12).sum())
        comparisons.loc[ix,'losses']=int((favourable< -1e-12).sum())
    comparisons.to_csv(OUT/'audited_paired_comparisons.csv',index=False)
    comparisons.to_csv(OUT/'paired_comparisons.csv',index=False)
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    summary['contrasts']=comparisons.to_dict('records')
    summary['comparison_win_direction']='smaller MAE/RMSE/regret/batch mean is favourable; larger correlations/recall/hits/precision/enrichment is favourable'
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    result=dict(status='PASS',cells=len(specs),metric_rows=len(values),
                maximum_metric_difference=max_difference,training_query_disjoint=True,
                original_D0_test_indices_reproduced=True,equal_900_label_budget=True,
                metrics_recomputed_from_predictions=True,model_calls_added=0,
                short_source_pools='batch_rows=min(20,test_rows); only full pools with>=20 rows used for headline precision20',
                interval_scope='conditional fixed-table split variation; no independent external test')
    (OUT/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
