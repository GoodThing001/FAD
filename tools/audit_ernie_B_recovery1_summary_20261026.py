"""Independent saved-table review of paired estimates, budgets and decisions."""
from pathlib import Path
import json,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
NAME='ernie_round13_B_recovery1_20261026';R=ROOT/'reports'/NAME
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    p=read(ROOT/'configs/experiments'/NAME/'frozen_plan.json');d=read(R/'stage_decision.json');a=read(R/'independent_audit.json');ledger=read(R/'call_ledger.json')
    assert a['status']=='PASS' and a['prediction_cells']==480
    m=pd.read_csv(R/'independently_recomputed_metrics.csv',float_precision='round_trip')
    assert len(m)==480 and not m.duplicated(['phase','seed','recipe_id']).any()
    assert m.groupby(['phase','seed']).size().eq(8).all()
    pairs=pd.read_csv(R/'paired_comparisons.csv',float_precision='round_trip')
    assert len(pairs)==30 and not pairs.duplicated(['phase','baseline','metric']).any()
    rng=np.random.default_rng(2026102613);resample=rng.integers(0,30,(20000,30))
    for _,row in pairs.iterrows():
        part=m[m.phase==row.phase]
        candidate=part[part.recipe_id=='B'].sort_values('seed')[row.metric].to_numpy()
        baseline=part[part.recipe_id==row.baseline].sort_values('seed')[row.metric].to_numpy()
        delta=candidate-baseline;level=float(row.confidence_level)
        expected_level=.975 if row.baseline=='T' and row.metric=='spearman' else (1-.05/3 if row.baseline.startswith('M_B_') and row.metric=='spearman' else .95)
        assert abs(level-expected_level)<1e-15
        ci=np.percentile(delta[resample].mean(axis=1),[50*(1-level),50*(1+level)])
        assert len(delta)==30 and np.isfinite(delta).all()
        assert np.allclose([row['mean'],row['median'],row.ci_low,row.ci_high],[delta.mean(),np.median(delta),*ci],atol=1e-12,rtol=1e-12)
        assert (row.wins,row.ties,row.losses)==(sum(delta>1e-12),sum(abs(delta)<=1e-12),sum(delta< -1e-12))
    cost=pd.read_csv(R/'cold_costs_by_seed.csv',float_precision='round_trip');assert len(cost)==60
    assert np.allclose(cost.ratio_B_over_T,cost.B_complete_cold_seconds/cost.T_complete_cold_seconds)
    ratio=float(np.median(cost.B_complete_cold_seconds/cost.T_complete_cold_seconds))
    assert abs(ratio-d['costs']['median_seedwise_ratio_B_over_T'])<1e-12
    timings=pd.DataFrame(read(R/'endpoint_timings.json')['rows']);assert len(timings)==24
    b=timings[timings.arm=='B'];single=float(b[b.n_query==1].complete_e2e_seconds.max());batch=float(b[b.n_query==401].complete_e2e_seconds.max())
    def difference(phase,metric):
        q=m[m.phase==phase];return q[q.recipe_id=='B'].sort_values('seed')[metric].to_numpy()-q[q.recipe_id=='T'].sort_values('seed')[metric].to_numpy()
    delta=difference('random','spearman');lower=float(np.quantile(delta[resample].mean(1),.0125))
    gates={
        'random_delta_spearman_min_005':delta.mean()>=.005,
        'random_primary_975_lower_positive':lower>0,
        'random_win_fraction_min_60':np.mean(delta>1e-12)>=.6,
        'random_top10_delta_min_minus001':difference('random','top10_recall').mean()>=-.01,
        'random_regret_increase_max_05':difference('random','best10_regret').mean()<=.5,
        'group_delta_spearman_min_minus001':difference('motif','spearman').mean()>=-.01,
        'group_top10_delta_min_minus002':difference('motif','top10_recall').mean()>=-.02,
        'group_regret_increase_max_1':difference('motif','best10_regret').mean()<=1,
        'complete_predictions_states_and_audit':True,
        'cold_ratio_median_max_50':ratio<=50,
        'single_e2e_max_60_seconds':single<=60,
        'query401_e2e_max_60_seconds':batch<=60}
    assert gates==d['gates']
    mechanism=pairs[(pairs.phase=='random')&(pairs.metric=='spearman')&(pairs.baseline.isin(['M_B_RND','M_B_PRIOR']))]
    assert len(mechanism)==2 and d['mechanism_adjusted_pretraining_attribution']==bool((mechanism.ci_low>0).all())
    assert d['mechanism_required_for_confirmation'] is False
    mean=float(m[(m.phase=='random')&(m.recipe_id=='B')].spearman.mean())
    assert d['overall_gates_pass']==all(gates.values()) and d['confirmation_eligible']==(all(gates.values()) and mean>=.60)
    assert not d['confirmation_started'] and not d['confirmation_authorized']
    expected={k:p['budget'][k] for k in ['encoder_inputs','contexts','predicts','logical_views','tree_fits']}
    assert ledger['attempts']==ledger['completed']==expected
    inherited=read(R/'continuation_acceptance.json')['inherited_ledger']
    assert inherited['encoder_wall_seconds']==inherited['model_wall_seconds']==53.57919795601629
    assert ledger['encoder_wall_seconds']>=inherited['encoder_wall_seconds'] and ledger['encoder_wall_seconds']<=600 and ledger['model_wall_seconds']<=3600
    original=read(ROOT/'configs/experiments/ernie_round13_B_20261026/frozen_plan.json')
    assert p['batch_start_unix']==original['batch_start_unix'] and p['batch_deadline_unix']==original['batch_deadline_unix']
    assert read(ROOT/'reports/ernie_round13_B_20261026/stage_decision.json')['status']=='CLOSED_FAILED_IMPLEMENTATION'
    result={'status':'PASS_INDEPENDENT_SAVED_TABLE_REVIEW','paired_rows_recomputed':len(pairs),'prediction_cells':480,'seedwise_cost_ratios_checked':60,'endpoint_timings_checked':24,'decision_gates_recomputed':gates,'original_budget_and_deadline_inherited':True,'original_failed_package_preserved':True,'model_calls_added':0,'written_unix':time.time()}
    (R/'independent_summary_review.json').write_text(json.dumps(result,default=lambda x:bool(x),indent=2)+'\n',encoding='utf-8');print(json.dumps({'status':result['status'],'pairs':len(pairs),'model_calls_added':0}))
if __name__=='__main__':main()
