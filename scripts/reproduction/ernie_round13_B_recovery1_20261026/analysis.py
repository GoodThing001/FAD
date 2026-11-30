"""Frozen paired analysis and route-B-only scientific/cost decision."""
import numpy as np,pandas as pd
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import REPORT,out,read,write,plan
def paired(delta,ix,level):
    delta=np.asarray(delta,float)
    if delta.shape!=(30,) or not np.isfinite(delta).all():raise ValueError('complete_30_pairs_required')
    samples=delta[ix].mean(1);lo,hi=np.quantile(samples,[(1-level)/2,(1+level)/2])
    return {'mean':float(delta.mean()),'median':float(np.median(delta)),'ci_low':float(lo),'ci_high':float(hi),'confidence_level':level,'wins':int((delta>1e-12).sum()),'ties':int((abs(delta)<=1e-12).sum()),'losses':int((delta< -1e-12).sum()),'n_pairs':30}

def summarize(metrics,audit):
    frozen=plan();ix=np.random.default_rng(2026102613).integers(0,30,(20000,30));records=[]
    for phase in ['random','motif']:
        part=metrics[metrics.phase==phase]
        for baseline in ['T','M_B_RND','M_B_PRIOR','B_XGB','B_FUSION']:
            for metric in ['spearman','top10_recall','best10_regret']:
                a=part[part.recipe_id=='B'].sort_values('seed')[metric].to_numpy();b=part[part.recipe_id==baseline].sort_values('seed')[metric].to_numpy()
                level=.975 if baseline=='T' and metric=='spearman' else (1-.05/3 if baseline.startswith('M_B_') and metric=='spearman' else .95)
                records.append({'phase':phase,'candidate':'B','baseline':baseline,'metric':metric,'direction':'candidate_minus_baseline',**paired(a-b,ix,level)})
    pairs=pd.DataFrame(records);pairs.to_csv(REPORT/'paired_comparisons.csv',index=False,float_format='%.17g')
    def r(phase,baseline,metric):return next(x for x in records if x['phase']==phase and x['baseline']==baseline and x['metric']==metric)
    costs=[];features=read(out('prepare')/'feature_costs.json')
    extraction=read(out('extract')/'PT_costs.json')['physical_state_seconds']+read(out('extract')/'common_setup.json')['wall_seconds']+read(REPORT/'inherited_extract_process_cost.json')['runner_and_process_overhead_seconds']
    for phase in ['random','motif']:
        process=read(REPORT/'process_costs'/(phase+'.json'))['runner_and_process_overhead_seconds']
        for seed in frozen[phase+'_seeds']:
            d=metrics[(metrics.phase==phase)&(metrics.seed==seed)].set_index('recipe_id')
            def modelcost(arm):return float(d.loc[arm,'runtime_startup_seconds']+d.loc[arm,'fit_seconds']+d.loc[arm,'prediction_seconds'])+process
            t=features['p12_seconds']+modelcost('T');b=features['p12_seconds']+extraction+modelcost('B')
            costs.append({'phase':phase,'seed':seed,'T_complete_cold_seconds':t,'B_complete_cold_seconds':b,'ratio_B_over_T':b/t,'B_full_extraction_seconds_not_amortized':extraction})
    c=pd.DataFrame(costs);c.to_csv(REPORT/'cold_costs_by_seed.csv',index=False,float_format='%.17g')
    times=read(REPORT/'endpoint_timings.json')['rows'];btimes=[x for x in times if x['arm']=='B'];single=max(x['complete_e2e_seconds'] for x in btimes if x['n_query']==1);batch=max(x['complete_e2e_seconds'] for x in btimes if x['n_query']==401)
    rank=r('random','T','spearman');group=r('motif','T','spearman')
    gates={
        'random_delta_spearman_min_005':rank['mean']>=.005,'random_primary_975_lower_positive':rank['ci_low']>0,'random_win_fraction_min_60':rank['wins']/30>=.6,
        'random_top10_delta_min_minus001':r('random','T','top10_recall')['mean']>=-.01,'random_regret_increase_max_05':r('random','T','best10_regret')['mean']<=.5,
        'group_delta_spearman_min_minus001':group['mean']>=-.01,'group_top10_delta_min_minus002':r('motif','T','top10_recall')['mean']>=-.02,'group_regret_increase_max_1':r('motif','T','best10_regret')['mean']<=1,
        'complete_predictions_states_and_audit':audit['status']=='PASS' and len(metrics)==480,'cold_ratio_median_max_50':float(c.ratio_B_over_T.median())<=50,'single_e2e_max_60_seconds':single<=60,'query401_e2e_max_60_seconds':batch<=60}
    attribution=all(r('random',arm,'spearman')['ci_low']>0 for arm in ['M_B_RND','M_B_PRIOR'])
    mean=float(metrics[(metrics.phase=='random')&(metrics.recipe_id=='B')].spearman.mean());allgates=all(gates.values());eligible=allgates and mean>=.60
    decision={'status':'COMPLETE_CONFIRMATION_ELIGIBLE_DEVELOPMENT_ONLY' if eligible else ('COMPLETE_EFFECTIVE_GAIN_BELOW_CONFIRMATION_ENTRY' if allgates else 'COMPLETE_NO_PROMOTION'),'gates':gates,'overall_gates_pass':allgates,'random_B_mean_spearman':mean,'random_B_minus_T':rank,'mechanism_adjusted_pretraining_attribution':attribution,'mechanism_required_for_confirmation':False,'confirmation_mean_entry_met':mean>=.60,'confirmation_eligible':eligible,'confirmation_authorized':False,'confirmation_started':False,'costs':{'full_table_B_extraction_per_cold_deployment_seconds':extraction,'median_seedwise_ratio_B_over_T':float(c.ratio_B_over_T.median()),'single_B_e2e_max_seconds':single,'query401_B_e2e_max_seconds':batch},'only_scientific_candidate':'B','mechanism_controls_are_not_candidates':True,'round12_state':'CLOSED_FAILED_IMPLEMENTATION','evidence':'same-table repeated held-out splits, not independent external validation','next_stage':'await user research decision; no automatic confirmation or algorithm experiments'}
    decision['primary_ranking_gain_supported']=rank['mean']>=.005 and rank['ci_low']>0 and rank['wins']/30>=.6
    decision['effective_ranking_gain_attributable_to_pretraining']=decision['primary_ranking_gain_supported'] and attribution
    write(REPORT/'stage_decision.json',decision)
    metrics.groupby(['phase','recipe_id'])[['spearman','top10_recall','best10_regret','mae','rmse']].mean().reset_index().to_csv(REPORT/'mean_metrics.csv',index=False,float_format='%.17g')
    return decision
