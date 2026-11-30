"""Read saved predictions, timing and call records without model imports."""
from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/tabpfn35_native_20261028'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    from scripts.reproduction.tabpfn35_native_20261028.audit import audit_action
    plan=read(ROOT/'configs/experiments/tabpfn35_native_20261028/frozen_plan.json');schedule=read(OUT/'action_schedule.json');decision=read(OUT/'stage_decision.json');calls=read(OUT/'call_ledger.json');complete=[];failure=[];physical=[];audits=[]
    for spec in schedule.values():
        folder=OUT/'actions'/spec['id']
        if (folder/'physical_process_cost.json').exists():physical.append(read(folder/'physical_process_cost.json'))
        if (folder/'COMPLETE.json').exists():complete.append(spec);audits.append(audit_action(spec,plan))
        if (folder/'FAILED.json').exists():failure.append({'action':spec['id'],**read(folder/'FAILED.json')})
    counts={'contexts_attempted':0,'contexts_completed':0,'predicts_attempted':0,'predicts_completed':0,'logical_views_charged':0,'logical_views_completed':0}
    for spec in schedule.values():
        folder=OUT/'actions'/spec['id'];ledger=folder/'call_ledger.json'
        if ledger.exists():
            previous={k:counts[k] for k in counts};current=read(ledger)
            for k in counts:counts[k]=current[k]
    # Physical intervals are serial; recorded subprocess wall is distinct from task elapsed.
    ordered=sorted(physical,key=lambda r:r['started_unix']);assert all(a['finished_unix']<=b['started_unix']+.01 for a,b in zip(ordered,ordered[1:]));physical_seconds=sum(v['full_cold_process_seconds'] for v in physical);assert abs(physical_seconds-calls['GPU_seconds'])<1e-5
    model_errors=[v for v in physical if v['return_code']!=0 or v['resource_stop']]
    if decision['status']=='COMPLETE_DEVELOPMENT':
        assert len(complete)==219 and not failure and not model_errors
        frame=pd.read_csv(OUT/'per_seed_metrics.csv');pairs=pd.read_csv(OUT/'paired_comparisons.csv');draws=np.load(OUT/'bootstrap_resampling.npz')['paired_seed_indices'];ratios=pd.read_csv(OUT/'per_seed_cold_cost_ratios.csv');cost=pd.read_csv(OUT/'physical_action_costs.csv')
        for _,row in pairs.iterrows():
            left,right=row.comparison.split('-');sub=frame[frame.phase==row.phase].pivot(index='seed',columns='flow',values='spearman').sort_index();v=(sub[left]-sub[right]).to_numpy();distribution=np.array([v[d].mean() for d in draws]);lo,hi=np.quantile(distribution,[.0125,.9875]);assert np.allclose([v.mean(),np.median(v),lo,hi],[row['mean'],row['median'],row.CI_lower,row.CI_upper],atol=1e-12,rtol=1e-12)
        for _,row in ratios.iterrows():
            sub=cost[(cost.stage=='main')&(cost.seed==row.seed)];a=sub[sub.flow==row.candidate].full_cold_process_seconds.iloc[0];b=sub[sub.flow=='T'].full_cold_process_seconds.iloc[0];assert abs(row.candidate_over_T-a/b)<1e-9
    else:assert len(complete)<219 or failure or read(OUT/'audit_FAILED.json')
    review={'status':'PASS_COMPLETE_SAVED_RECORDS' if decision['status']=='COMPLETE_DEVELOPMENT' else 'PASS_NOT_COMPLETE_SCOPE_AND_BUDGET_REVIEW','complete_actions':len(complete),'accepted_main_outputs':sum(s['stage']=='main' for s in complete),'failed_actions':[v['action'] for v in failure],'physical_actions':len(physical),'physical_model_stage_seconds':physical_seconds,'calls':calls,'additional_contexts':0,'additional_predicts':0,'performance_conclusion_allowed':decision['status']=='COMPLETE_DEVELOPMENT'}
    (OUT/'local_independent_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(review,ensure_ascii=False))
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT));main()
