"""Read saved predictions, timing and call records without model imports."""
from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/tabpfn35_native_recovery2_20261028'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    from scripts.reproduction.tabpfn35_native_recovery2_20261028.audit import audit_action
    plan=read(ROOT/'configs/experiments/tabpfn35_native_recovery2_20261028/frozen_plan.json');schedule=read(OUT/'action_schedule.json');decision=read(OUT/'stage_decision.json');calls=read(OUT/'call_ledger.json');complete=[];failure=[];physical=[];audits=[]
    for spec in schedule.values():
        folder=OUT/'actions'/spec['id']
        if (folder/'physical_process_cost.json').exists():physical.append(read(folder/'physical_process_cost.json'))
        if (folder/'COMPLETE.json').exists():
            receipt=read(folder/'COMPLETE.json');expected_predicts=3 if spec['stage']=='synthetic' else 1;assert receipt['contexts']==1 and receipt['predicts']==expected_predicts and receipt['views']==8*expected_predicts
            complete.append(spec);audits.append(audit_action(spec,plan))
            if spec['flow']!='T':
                for variant in (['original','single','changed'] if spec['stage']=='synthetic' else ['original']):
                    z=np.load(folder/variant/'prediction.npz');borders=z['raw_borders'].astype(float);width=np.diff(borders);means=borders[:-1]+width/2;means[0]=borders[1]-width[0]/.6744897501960817*np.sqrt(2/np.pi);means[-1]=borders[-2]+width[-1]/.6744897501960817*np.sqrt(2/np.pi);assert np.allclose(z['mean_bucket_probabilities']@means,z['prediction'],atol=1e-5,rtol=1e-5)
                if spec['stage']=='synthetic':
                    from scripts.reproduction.tabpfn35_record_validation_20261028.state_record import load_snapshot,differences
                    baseline=None
                    for variant in ['original','single','changed']:
                        events=load_snapshot(folder/variant,'GPU_training_fits');assert len(events)>0;state={str(e['member'])+':'+str(e['step']):{'input':e['input'],'statistics':e['fitted_statistics']} for e in events}
                        if baseline is None:baseline=state
                        else:assert not differences(baseline,state)

        if (folder/'FAILED.json').exists():failure.append({'action':spec['id'],**read(folder/'FAILED.json')})
    counts={'contexts_attempted':0,'contexts_completed':0,'predicts_attempted':0,'predicts_completed':0,'logical_views_charged':0,'logical_views_completed':0}
    for spec in schedule.values():
        folder=OUT/'actions'/spec['id'];ledger=folder/'call_ledger.json'
        if ledger.exists():
            previous={k:counts[k] for k in counts};current=read(ledger)
            for k in counts:counts[k]=current[k]
    # Physical intervals are serial; recorded subprocess wall is distinct from task elapsed.
    for history in ['original_P','recovery1_P']:
        physical.append(read(OUT/'historical_failed_actions'/history/'physical_process_cost.json'))
    ordered=sorted(physical,key=lambda r:r['started_unix']);assert all(a['finished_unix']<=b['started_unix']+.01 for a,b in zip(ordered,ordered[1:]));physical_seconds=sum(v['full_cold_process_seconds'] for v in physical);assert abs(physical_seconds-calls['GPU_seconds'])<1e-5
    model_errors=[v for v in physical[:len(physical)-2] if v['return_code']!=0 or v['resource_stop']]
    if decision['status']=='COMPLETE_DEVELOPMENT':
        assert len(complete)==219 and not failure and not model_errors
        from scripts.reproduction.tabpfn35_record_validation_20261028.budget_contract import validate_completed_ledger
        validate_completed_ledger(read(OUT/'expected_completion.json'),calls)
        assert len(physical)==221
        frame=pd.read_csv(OUT/'per_seed_metrics.csv');pairs=pd.read_csv(OUT/'paired_comparisons.csv');draws=np.load(OUT/'bootstrap_resampling.npz')['paired_seed_indices'];ratios=pd.read_csv(OUT/'per_seed_cold_cost_ratios.csv');cost=pd.read_csv(OUT/'physical_action_costs.csv')
        for _,row in pairs.iterrows():
            left,right=row.comparison.split('-');sub=frame[frame.phase==row.phase].pivot(index='seed',columns='flow',values='spearman').sort_index();v=(sub[left]-sub[right]).to_numpy();distribution=np.array([v[d].mean() for d in draws]);lo,hi=np.quantile(distribution,[.0125,.9875]);assert np.allclose([v.mean(),np.median(v),lo,hi],[row['mean'],row['median'],row.CI_lower,row.CI_upper],atol=1e-12,rtol=1e-12)
        for _,row in ratios.iterrows():
            sub=cost[(cost.stage=='main')&(cost.seed==row.seed)];a=sub[sub.flow==row.candidate].full_cold_process_seconds.iloc[0];b=sub[sub.flow=='T'].full_cold_process_seconds.iloc[0];assert abs(row.candidate_over_T-a/b)<1e-9
        from scipy.stats import rankdata,pearsonr
        strat=pd.read_csv(OUT/'distance_stratification_per_seed.csv').set_index(['phase','seed','flow','stratum'])
        samples=pd.read_csv(OUT/'per_sample_predictions.csv.gz',dtype={'candidate_id':str}).groupby(['phase','seed','flow'])
        distance_cache={};sample_rows=0;stratum_rows=0
        for spec in complete:
            if spec['stage']!='main':continue
            folder=OUT/'actions'/spec['id'];z=np.load(folder/'input_indices_and_truth.npz');p=np.load(folder/'original/prediction.npz')['prediction'];key=(spec['phase'],spec['seed'])
            if key not in distance_cache:
                a=z['test_codes'];b=z['train_codes'];d=(a[:,None,:]!=b[None,:,:]).sum(-1).min(1);known={tuple(v[:5]) for v in b};seen=np.array([tuple(v[:5]) in known for v in a]);distance_cache[key]=(d,seen)
            d,seen=distance_cache[key];masks={'distance1':d==1,'distance2':d==2,'distance_ge3':d>=3,'first_fragment_seen':seen,'first_fragment_unseen':~seen}
            sub=samples.get_group((spec['phase'],spec['seed'],spec['flow']));assert sub.canonical_index.is_unique;sub=sub.set_index('canonical_index').loc[z['test']];sample_rows+=len(sub)
            assert np.array_equal(sub.candidate_id.to_numpy(dtype=str),z['candidate_id'])
            assert np.allclose(sub.truth,z['truth'],atol=1e-10,rtol=1e-10) and np.allclose(sub.prediction,p,atol=1e-10,rtol=1e-10)
            assert np.array_equal(sub.nearest_train_Hamming12,d) and np.array_equal(sub.first_fragment_seen,seen)
            for name,mask in masks.items():
                row=strat.loc[(spec['phase'],spec['seed'],spec['flow'],name)];n=int(mask.sum());assert row.n_test==n;stratum_rows+=1
                if n>=20 and np.ptp(z['truth'][mask])>0 and np.ptp(p[mask])>0:
                    rho=float(pearsonr(rankdata(z['truth'][mask]),rankdata(p[mask]))[0]);assert abs(rho-row.spearman)<1e-10
                else:assert pd.isna(row.spearman)
        assert sample_rows==sum(len(g) for _,g in samples) and stratum_rows==len(strat)==900
    else:assert len(complete)<219 or failure or read(OUT/'audit_FAILED.json')
    review={'status':'PASS_COMPLETE_SAVED_RECORDS' if decision['status']=='COMPLETE_DEVELOPMENT' else 'PASS_NOT_COMPLETE_SCOPE_AND_BUDGET_REVIEW','complete_actions':len(complete),'accepted_main_outputs':sum(s['stage']=='main' for s in complete),'failed_actions':[v['action'] for v in failure],'physical_actions':len(physical),'physical_model_stage_seconds':physical_seconds,'per_sample_export_rows_checked':sample_rows if decision['status']=='COMPLETE_DEVELOPMENT' else None,'distance_stratum_rows_checked':stratum_rows if decision['status']=='COMPLETE_DEVELOPMENT' else None,'calls':calls,'additional_contexts':0,'additional_predicts':0,'performance_conclusion_allowed':decision['status']=='COMPLETE_DEVELOPMENT'}
    (OUT/'local_independent_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(review,ensure_ascii=False))
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT));main()
