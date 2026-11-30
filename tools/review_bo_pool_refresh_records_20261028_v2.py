"""Local numerical delivery review using saved arrays and records only."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,rankdata

ROOT=Path(__file__).resolve().parents[1];TAG='bo_pool_refresh_20261028'
SOURCE=ROOT/'evidence'/TAG/'remote_archive_delivery_20261028'/'reports'/TAG
DELIVERY='bo_pool_refresh_20261028_delivery2'
OUT=ROOT/'reports'/DELIVERY

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,v):Path(path).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def order(v,ids):return np.lexsort((ids,v))
def metric(y,p,ids):
    k=int(np.ceil(len(y)*.1));a=order(y,ids);b=order(p,ids)
    return {'spearman':float(pearsonr(rankdata(y),rankdata(p))[0]) if np.ptp(p)>0 else 0.,
      'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(y[b[:10]].min()-y.min()),
      'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}
def md(df):
    t=df.copy()
    for k in t:
        if pd.api.types.is_float_dtype(t[k]):t[k]=t[k].map(lambda v:'—' if pd.isna(v) else f'{v:.6f}')
    return '| '+' | '.join(t.columns)+' |\n| '+' | '.join(['---']*len(t.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in t.itertuples(index=False,name=None))

def main():
    p=read(ROOT/'configs/experiments'/TAG/'frozen_plan.json');OUT.mkdir(exist_ok=False)
    assert read(SOURCE/'model_COMPLETE.json')['seeds']==30
    assert read(SOURCE/'stage_scope.json')['complete_seeds']==30
    decision={'status':'NOT_COMPLETE_REPORTING_FAILURE','numerical_matrix_complete':True,'original_run_marker':'FAILED','new_model_calls':0,'automatic_confirmation':False}
    assert read(SOURCE/'independent_array_audit.json')['status']=='PASS_COMPLETE_SAVED_ARRAYS'
    counters=read(SOURCE/'call_ledger.json')['counts']
    expected={'ensemble_fits_attempted':3330,'ensemble_fits_completed':3330,'member_fits_attempted':33300,'member_fits_completed':33300,
      'ensemble_predictions_attempted':3270,'ensemble_predictions_completed':3270,'member_predictions_attempted':16350,
      'tabicl_contexts_attempted':300,'tabicl_contexts_completed':300,'tabicl_predictions_attempted':300,'tabicl_predictions_completed':300,
      'tabicl_views_charged':2400,'tabicl_views_completed':2400,'KB_temporary_updates_attempted':2850,'KB_temporary_updates_completed':2850}
    for k,v in expected.items():assert counters[k]==v,(k,counters[k],v)
    frame=pd.read_csv(ROOT/p['data_path']);truth=frame.gbsa.to_numpy(float);ids=frame.candidate_id.to_numpy(dtype=str)
    final=pd.read_csv(SOURCE/'final_per_seed.csv');batch=pd.read_csv(SOURCE/'batch_per_seed.csv');assert len(final)==150 and len(batch)==750
    recomputed=[];fitcost=[];diagnostics=[]
    for seed in p['seeds']:
        base=SOURCE/'seeds'/str(seed);split=read(base/'split.json');initial=np.array(split['initial']);pool=np.array(split['P0']);h=np.array(split['holdout'])
        assert len(initial)==200 and len(pool)==1403 and len(h)==401 and len(set(initial)|set(pool)|set(h))==2004
        top=set(pool[order(truth[pool],ids[pool])[:141]])
        for arm in p['arms']:
            known=initial.copy();queries=[]
            for number in range(1,6):
                q=read(base/arm/f'batch{number}/query_and_reveal.json');chosen=np.array(q['chosen'])
                assert q['known_before']==known.tolist() and len(chosen)==20 and not set(chosen)&set(known)
                assert set(chosen)<=set(pool) and not set(chosen)&set(h) and np.array_equal(q['returned_truth'],truth[chosen])
                queries.extend(chosen);known=np.r_[known,chosen]
                row=batch[(batch.seed==seed)&(batch.arm==arm)&(batch.batch==number)].iloc[0]
                assert np.isclose(row.discovery_regret,truth[queries].min()-truth[pool].min(),atol=1e-10,rtol=0)
                assert np.isclose(row.pool_top10_recall,len(set(queries)&top)/141,atol=1e-12,rtol=0)
            assert len(set(queries))==100
            z=np.load(base/arm/'final_holdout/predictions.npz');e=np.load(base/arm/'final_holdout/evaluation.npz')
            assert np.array_equal(e['indices'],h) and np.array_equal(e['truth'],truth[h]) and np.array_equal(e['known'],known)
            assert z['raw_views'].shape==(8,401) and np.allclose(z['raw_views'].mean(0),z['prediction'],atol=1e-6,rtol=1e-6)
            values=metric(truth[h],z['prediction'],ids[h]);row=final[(final.seed==seed)&(final.arm==arm)].iloc[0]
            for key,v in values.items():assert np.isclose(row['holdout_'+key],v,atol=1e-10,rtol=0)
            result={'seed':seed,'arm':arm,'discovery_regret':float(truth[queries].min()-truth[pool].min()),
              'pool_top10_recall':len(set(queries)&top)/141,**{'holdout_'+k:v for k,v in values.items()}}
            recomputed.append(result)
            if arm in ['E','L','K']:
                costs=[read(base/'shared_initial_fit/cost.json')]+[read(base/arm/f'batch{b}/returned_fit/cost.json') for b in range(1,6)]
                if arm=='K':costs += [read(base/arm/f'batch{b}/KB_fit{s:02d}/cost.json') for b in range(1,6) for s in range(1,20)]
                assert len(costs)==(101 if arm=='K' else 6)
                assert np.isclose(sum(c['wall_seconds'] for c in costs),row.selection_fit_seconds,atol=1e-8,rtol=0),'all inner validation/refit/KB costs included'
                fitcost.append({'seed':seed,'arm':arm,'ensemble_fit_states_in_standalone_flow':len(costs),
                  'all_fit_wall_seconds':sum(c['wall_seconds'] for c in costs),
                  'selection_epoch_seconds':sum(c['selection_seconds'] for c in costs),
                  'refit_selected_epoch_seconds':sum(c['refit_seconds'] for c in costs)})
        raw=np.load(base/'initial_uncertainty_holdout/predictions.npz')['members'];std=raw.std(0);error=abs(raw.mean(0)-truth[h]);lo,hi=np.quantile(raw,[.1,.9],axis=0,method='linear')
        diagnostics.append({'seed':seed,'error_disagreement_spearman':float(pearsonr(rankdata(std),rankdata(error))[0]),
          'q10_q90_empirical_coverage':float(np.mean((truth[h]>=lo)&(truth[h]<=hi))),
          'q10_q90_mean_width':float(np.mean(hi-lo)),'mean_absolute_error':float(error.mean())})
    independent=pd.DataFrame(recomputed);independent.to_csv(OUT/'delivery_recomputed_final_per_seed.csv',index=False)
    pd.DataFrame(fitcost).to_csv(OUT/'selection_and_KB_cost_reconstruction.csv',index=False)
    draw=np.load(SOURCE/'bootstrap_draws.npy');assert np.array_equal(draw,np.random.default_rng(p['bootstrap_seed']).integers(0,30,size=(10000,30)))
    wide=independent.pivot(index='seed',columns='arm',values='discovery_regret').sort_index();pairs=pd.read_csv(SOURCE/'paired_comparisons.csv')
    for baseline in ['E','T']:
        difference=(wide[baseline]-wide.K).to_numpy();ci=np.percentile(difference[draw].mean(1),[1.25,98.75]);row=pairs[(pairs.candidate=='K')&(pairs.baseline==baseline)].iloc[0]
        assert np.isclose(difference.mean(),row.mean_benefit,atol=1e-12,rtol=0) and np.allclose(ci,[row.CI_low,row.CI_high],atol=1e-12,rtol=0)
    score=independent.pivot(index='seed',columns='arm',values='holdout_spearman')
    tops=independent.pivot(index='seed',columns='arm',values='pool_top10_recall')
    primary=pairs[pairs.family=='primary']
    recall_delta=float((tops['K']-tops['T']).mean());rho_delta=float((score['K']-score['T']).mean())
    decision.update(worth_further_validation=bool((primary.mean_benefit>=.5).all() and (primary.CI_low>0).all() and recall_delta>=-.02 and rho_delta>=-.01),pool_top10_K_minus_T=recall_delta,holdout_T_evaluator_spearman_K_minus_T=rho_delta,primary_comparisons=primary.astype(object).where(pd.notna(primary),None).to_dict('records'),scope='complete numerical matrix; original runner reporting failed; saved-record analysis only')
    decision.update(all_planned_model_calls_complete=True,saved_array_audit_pass=True,
      technical_failure_phase='report_summary_column_T_attribute_access',full_pipeline_DONE=False,
      confirmation_started=False,new_GBSA_calculations=0,new_candidates_outside_table=0)
    write(OUT/'stage_decision.json',decision)
    for source in SOURCE.iterdir():
        if source.is_file() and source.suffix in ['.csv','.json','.png','.svg','.npy']:
            target=(OUT/'source_records'/source.name) if source.suffix=='.json' else OUT/source.name
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(source,target)
    summary=independent.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    cost_columns=['seed','arm','selection_fit_seconds','selection_predict_seconds','common_evaluation_context_seconds',
      'common_evaluation_predict_seconds','T_evaluation_context_reused_from_final_feedback','shared_initial_dependency_seconds',
      'arm_physical_wall_seconds','resident_standalone_flow_seconds']
    costs=final[cost_columns].copy()
    costs.to_csv(OUT/'complete_cost_per_seed.csv',index=False)
    costsummary=costs.groupby('arm',sort=False)[['selection_fit_seconds','selection_predict_seconds','common_evaluation_predict_seconds','resident_standalone_flow_seconds']].median().reset_index()
    diag=pd.DataFrame(diagnostics);diag.to_csv(OUT/'delivery_uncertainty_recomputed.csv',index=False)
    bins=pd.read_csv(SOURCE/'uncertainty_bins.csv');binsummary=bins.groupby('disagreement_bin')[['mean_disagreement','mean_absolute_error','q10_q90_coverage']].mean().reset_index()
    diagnostic_summary=diag.drop(columns='seed').agg(['mean','median']).reset_index(names='statistic')
    gates=[]
    for baseline in ['E','T']:
        row=pairs[(pairs.candidate=='K')&(pairs.baseline==baseline)].iloc[0]
        gates.extend([{'criterion':'K_vs_'+baseline+'_mean_regret_benefit','observed':float(row.mean_benefit),'threshold':'>=0.5','passed':bool(row.mean_benefit>=.5)},
          {'criterion':'K_vs_'+baseline+'_corrected_CI_lower','observed':float(row.CI_low),'threshold':'>0','passed':bool(row.CI_low>0)}])
    gates.extend([{'criterion':'pool_top10_K_minus_T','observed':decision['pool_top10_K_minus_T'],'threshold':'>=-0.02','passed':decision['pool_top10_K_minus_T']>=-.02},
      {'criterion':'common_holdout_spearman_K_minus_T','observed':decision['holdout_T_evaluator_spearman_K_minus_T'],'threshold':'>=-0.01','passed':decision['holdout_T_evaluator_spearman_K_minus_T']>=-.01}])
    assert all(g['passed'] for g in gates)==decision['worth_further_validation']
    write(OUT/'delivery_gate_review.json',{'frozen_gate_values':gates,'worth_further_validation':decision['worth_further_validation']})
    costsummary.to_csv(OUT/'cost_comparison_summary.csv',index=False);binsummary.to_csv(OUT/'uncertainty_bins_summary.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    curves=pd.read_csv(SOURCE/'discovery_curve.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for arm in p['arms']:
        block=curves[curves.arm==arm];axes[0].plot(block.queried,block.discovery_regret,'o-',label=arm)
        axes[1].plot(block.queried,block.pool_top10_recall,'o-',label=arm)
    axes[0].set_ylabel('Discovery regret (lower better)');axes[1].set_ylabel('P0 top-10% recall')
    for ax in axes:ax.set_xlabel('Returned queries');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('discovery_curves.'+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.boxplot([costs[costs.arm==a].resident_standalone_flow_seconds for a in p['arms']],labels=p['arms'])
    ax.set_yscale('log');ax.set_ylabel('Resident complete arm flow seconds');ax.grid(alpha=.2);fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('complete_cost.'+ext),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].plot(binsummary.disagreement_bin,binsummary.mean_absolute_error,'o-')
    axes[0].set_xlabel('Disagreement quartile');axes[0].set_ylabel('Mean absolute holdout error')
    axes[1].hist(diag.q10_q90_empirical_coverage,bins=10);axes[1].set_xlabel('Empirical q10-q90 coverage');axes[1].set_ylabel('Seed count')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('uncertainty_diagnosis.'+ext),dpi=180)
    plt.close(fig)
    resource=read(SOURCE/'model_stage_cost.json');startup=read(SOURCE/'runtime_startup.json')
    seed_cpu=sum(read(SOURCE/'seeds'/str(s)/'COMPLETE.json')['CPU_seconds'] for s in p['seeds'])
    review={'status':'PASS_LOCAL_SAVED_RECORD_RECOMPUTATION_RUNNER_FAILED','complete_seeds':30,'arms':5,'batch_records':750,'new_queries_recorded':15000,
      'common_holdout_predictions':150,'holdout_prediction_rows':60150,'primary_corrected_comparisons_recomputed':2,
      'all_selection_and_KB_dependencies_recovered':True,'expected_attempt_counts':expected,'additional_model_calls':0,
      'CPU_known_components_seconds':seed_cpu+startup['runtime_setup_CPU_seconds'],
      'CPU_scope':'runtime setup plus seed model execution; driver, inter-seed I/O and saved-array audit CPU not separately fully measured',
      'full_process_CPU_seconds':None,'GPU_peak_scope':'NVML sampling every approximately5s; not continuous peak instrumentation',
      'scientific_configuration_unchanged':True,'original_runner_FAILED_preserved':True,'full_pipeline_DONE':False,'source':str(SOURCE.relative_to(ROOT))}
    write(OUT/'delivery_review.json',review)
    report=ROOT/'docs/汇报/深度集成不确定性与TabICL贪心有限池离线比较_20261028_保存记录独立复算.md';assert not report.exists()
    text='# 深度集成不确定性选样与TabICL贪心：完整数值矩阵与保存记录复算\n\n'
    text+='数值矩阵完成30种子、五臂、每臂5批×20条查询，所有最终300标签由同规格固定TabICL评价。服务器保存数组审计和本地只读复算通过；原运行器因汇总列访问错误保持FAILED，整批没有全流程DONE标记。**值得进一步验证：'+str(decision['worth_further_validation'])+'**。\n\n'
    text+='## 发现与共同holdout\n\n'+md(summary)+'\n\n'
    text+='R为随机，T为固定TabICL贪心，E为深度集成均值贪心，L为0.10分位数LCB，K为LCB＋KB。发现regret仅含新增查询，不含初始200条；P0真实顶部集合为141条。holdout指标全部使用各臂最终300条真实标签的共同TabICL评价器，避免将选样代理能力混入数据学习价值。\n\n'
    best=summary.loc[summary.discovery_regret.idxmin()]
    text+='![五臂发现](../../reports/'+DELIVERY+'/discovery_curves.png)\n\n'
    text+=f"100条新增查询后，{best['arm']}的平均发现regret最低，为{best['discovery_regret']:.6f}；这是描述性排序，是否支持K继续验证仍由预定配对门槛判断。右图展示顶部召回随查询增长的响应，不能以共同holdout排序替代发现效果。\n\n"
    text+='## 两项主要比较\n\n'+md(pairs[pairs.family=='primary'])+'\n\n'
    ke=pairs[(pairs.candidate=='K')&(pairs.baseline=='E')].iloc[0]
    kt=pairs[(pairs.candidate=='K')&(pairs.baseline=='T')].iloc[0]
    text+=f"LCB＋KB相对同一深度集成均值贪心的平均发现收益为{ke.mean_benefit:+.6f}，相对固定TabICL贪心为{kt.mean_benefit:+.6f}。前者检验同代理下的采集组合，后者检验是否超越强对照；二者不能互相替代。\n\n"
    text+='收益为对照最终发现regret减K；正值有利。10000次共同种子bootstrap，各用双侧97.5%区间。胜平负容差1e-12；集中度的净收益分母允许负收益抵消，故可能超过1，不能与正收益占比混用。主要两项均需平均收益≥0.5且区间下界>0，同时约束K相对T的P0召回差≥−0.02、共同holdout Spearman差≥−0.01。\n\n'
    text+=md(pd.DataFrame(gates))+'\n\n'
    text+='预定描述性机制比较：\n\n'+md(pairs[pairs.family=='descriptive'])+'\n\n这些比较用于区分代理模型、分位数与批内KB的作用，不据此更换主终点、采集参数或晋级臂。\n\n'
    text+='## 不确定性诊断\n\n'+md(diagnostic_summary)+'\n\n'+md(binsummary)+'\n\n'
    text+='![不确定性诊断](../../reports/'+DELIVERY+'/uncertainty_diagnosis.png)\n\n'
    text+=f"最低、最高分歧四分组的平均绝对误差分别为{binsummary.iloc[0].mean_absolute_error:.6f}、{binsummary.iloc[-1].mean_absolute_error:.6f}；q10–q90平均经验覆盖为{diag.q10_q90_empirical_coverage.mean():.3%}。这些数值描述分歧与错误的关系，不将五成员分位数视作已校准区间，也不据此调整alpha。重复holdout出现不是新增独立样本。\n\n"
    text+=f"逐种子误差与分歧的Spearman均值为{diag.error_disagreement_spearman.mean():+.6f}；四分组误差未随分歧单调上升，原始q10–q90区间的经验覆盖也远低于名义80%。这批独立初始化带来的成员分歧未显示可靠的误差排序或覆盖能力；该结论不排除其他未测集成或不确定性构造。\n\n"
    text+='## 成本与资源\n\n'+md(costsummary)+'\n\n'
    text+='成本表是逐种子中位数，组件中位数不能相加作为总量。所有内验证选epoch、全部标签重拟合及每种子95个KB临时更新均已逐项回收。selection_and_KB_cost_reconstruction.csv包含K每种子101个拟合依赖、E/L各6个，初始拟合在物理账中仅发生一次，在独立部署成本中各计一次。\n\n'
    text+='![完整成本](../../reports/'+DELIVERY+'/complete_cost.png)\n\n对数尺度展示各臂完整驻留流程的成本跨度；含KB与早停开销，不能只比较最终一次fit。物理整批时间按单模型进程墙钟记录，独立流程费用不相加冒充经过时间。\n\n'
    pairedcost=costs.pivot(index='seed',columns='arm',values='resident_standalone_flow_seconds')
    text+=f"逐种子先计算K/T完整驻留流程比，再取中位数，结果为{np.median(pairedcost['K']/pairedcost['T']):.3f}倍。该比例用于成本比较，本轮性能判据未额外设置成本倍数阈值；24小时为唯一GPU墙钟硬预算。\n\n"
    text+=f"GPU模型进程墙钟{resource['wall_seconds']:.3f}秒；主机完整树RSS采样峰值{resource['peak_tree_RSS_GiB']:.3f}GiB；GPU进程NVML采样峰值{resource['peak_GPU_process_NVML_GiB']:.3f}GiB。已知CPU组件合计{review['CPU_known_components_seconds']:.3f}秒；完整进程CPU未全部独立计量，保持缺失。启动、权重加载、训练与推理成本分开保留，驻留费用不是额外实测的冷进程端到端时间。\n\n"
    text+='实际累计调用：\n\n'+md(pd.DataFrame([{'type':k,'attempted_or_completed':v} for k,v in counters.items()]))+'\n\n'
    text+='## 证据与决定\n\n'
    text+='[冻结方案](../../configs/experiments/'+TAG+'/frozen_plan.md)、[机读配置](../../configs/experiments/'+TAG+'/frozen_plan.json)、[配对表](../../reports/'+DELIVERY+'/paired_comparisons.csv)、[逐批表](../../reports/'+DELIVERY+'/batch_per_seed.csv)、[逐种子表](../../reports/'+DELIVERY+'/final_per_seed.csv)、[成本明细](../../reports/'+DELIVERY+'/complete_cost_per_seed.csv)、[本地复算](../../reports/'+DELIVERY+'/delivery_review.json)、[阶段决定](../../reports/'+DELIVERY+'/stage_decision.json)。完整逐批预测、查询、训练内选择和权重记录位于[证据目录](../../evidence/'+TAG+'/remote_archive_delivery_20261028/)。\n\n'
    text+='本轮是[Kelvin等](https://pmc.ncbi.nlm.nih.gov/articles/PMC12956344/)经验分位数与KB机制在当前P12任务上的适配，[作者采集源码](https://github.com/Self-Organizing-Systems-TU-Darmstadt/NANDRiboswitchDesignByBayesOpt/blob/main/bayesian_optimization/acquisition_functions.py)仅作阅读依据。五成员MLP、MSE、最小化方向及线性分位数均与论文完整系统有所区别。\n\n'
    text+='结论保持有限池离线适配范围：未验证2004条以外新候选，没有新增MMGBSA、样本外搜索或100种子确认。固定TabICL仍是研究强对照；本轮不会自动改变0.60阶段条件。未满足有限门槛时以这套配置结题，不追加网络、alpha、成员数或种子。\n'
    text+='\n## 运行器终态与唯一下一步\n\n原stdout记录了pandas将列名T按转置属性处理的汇总异常。全部模型与逐种子审计已在该异常前完成。本交付仅重算保存数组与配对记录，未重新训练、预测、改变科学规则或重启原批。原FAILED、源码和调用账保留。\n\n若需取得全流程DONE，唯一建议是另行授权零模型汇总结题run：只修正显式列访问并复用全部已审计记录，不重新选样、拟合或追加种子。本次不自行恢复原运行。\n'
    report.write_text(text,encoding='utf-8')
    print(json.dumps({'status':review['status'],'report':str(report),'decision':decision,'summary':summary.to_dict('records')},ensure_ascii=True))

if __name__=='__main__':main()
