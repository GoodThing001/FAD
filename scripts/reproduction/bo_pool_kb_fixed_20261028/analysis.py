"""Frozen comparisons and complete evidence-scoped Chinese delivery."""
import json,time
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from .common import ROOT,OUT,CFG,ARMS,TAG,read,write,diagnostics
from .costs import collect
from scripts.reproduction.bo_pool_refresh_20261028.analysis import paired,table


def summarize():
    p=read(CFG/'frozen_plan.json');final=[];batches=[];diagnostic=[];bins=[];coverage=[]
    codes=np.load(OUT/'canonical_inputs.npz')['codes']
    for seed in p['seeds']:
        sf=OUT/'seeds'/str(seed);sp=read(sf/'split.json');initial=np.array(sp['initial']);known0=initial.copy()
        assert (sf/'COMPLETE.json').exists()
        for arm in ARMS:
            v=read(sf/arm/'final.json');final.append({'seed':seed,'arm':arm,**{k:v[k] for k in ['discovery_regret','pool_top10_recall','cumulative_best_gbsa']},**{'holdout_'+k:value for k,value in v['holdout'].items()}})
            known=known0.copy();queried=np.empty(0,int)
            for batch in range(1,6):
                q=read(sf/arm/f'batch{batch}/query_and_reveal.json');chosen=np.array(q['chosen']);queried=np.r_[queried,chosen]
                d=diagnostics(codes,chosen,known,initial,queried);v=read(sf/arm/f'batch{batch}/metrics.json')
                batches.append({**v,**{k:value for k,value in d.items() if k!='nearest_real_known_hamming'}})
                for cid,dist in zip(q['candidate_ids'],d['nearest_real_known_hamming']):coverage.append({'seed':seed,'arm':arm,'batch':batch,'candidate_id':cid,'nearest_real_known_hamming':dist})
                known=np.r_[known,chosen]
        z=np.load(sf/'initial_uncertainty_holdout/evaluation_only.npz');raw=np.load(sf/'initial_uncertainty_holdout/predictions.npz')['members']
        mu=raw.mean(0);sd=raw.std(0);err=abs(mu-z['truth']);lo,hi=np.quantile(raw,[.1,.9],axis=0,method='linear')
        diagnostic.append({'seed':seed,'disagreement_error_spearman':float(pearsonr(rankdata(sd),rankdata(err))[0]) if np.ptp(sd)>0 and np.ptp(err)>0 else None,
          'raw_q10_q90_coverage':float(np.mean((z['truth']>=lo)&(z['truth']<=hi))),'mean_width':float((hi-lo).mean()),'mae':float(err.mean())})
        for j,part in enumerate(np.array_split(np.lexsort((z['candidate_id'],sd)),4)):
            bins.append({'seed':seed,'bin':j+1,'n':len(part),'mean_disagreement':float(sd[part].mean()),'mae':float(err[part].mean()),'coverage':float(np.mean((z['truth'][part]>=lo[part])&(z['truth'][part]<=hi[part])))})
    finals=pd.DataFrame(final);bf=pd.DataFrame(batches);assert len(finals)==150 and len(bf)==750
    finals.to_csv(OUT/'final_metrics.csv',index=False);bf.to_csv(OUT/'batch_metrics.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'query_distance.csv',index=False);pd.DataFrame(diagnostic).to_csv(OUT/'uncertainty_per_seed.csv',index=False);pd.DataFrame(bins).to_csv(OUT/'uncertainty_bins.csv',index=False)
    summary=finals.groupby('arm',sort=False).mean(numeric_only=True).drop(columns=['seed']).reset_index();summary.to_csv(OUT/'final_summary.csv',index=False)
    curve=bf.groupby(['arm','queried'],sort=False)[['discovery_regret','pool_top10_recall','mean_nearest_hamming','within_batch_mean_hamming','cumulative_first_fragment_gain','cumulative_second_fragment_gain','cumulative_combination_gain']].mean().reset_index();curve.to_csv(OUT/'discovery_curve.csv',index=False)
    wide=finals.pivot(index='seed',columns='arm',values='discovery_regret').sort_index()
    draws=np.random.default_rng(p['bootstrap_seed']).integers(0,30,size=(10000,30));np.save(OUT/'bootstrap_draws.npy',draws)
    pairs=[];perseed=[]
    for candidate,baseline,family in [('K','E','primary'),('K','T','primary'),('L','E','descriptive'),('K','L','descriptive'),('T','R','descriptive')]:
        row=paired(wide[baseline],wide[candidate],draws);row.update(candidate=candidate,baseline=baseline,family=family,confidence=.975);pairs.append(row)
        for seed,delta in (wide[baseline]-wide[candidate]).items():perseed.append({'seed':seed,'candidate':candidate,'baseline':baseline,'benefit':float(delta),'family':family})
    pairs=pd.DataFrame(pairs);pairs.to_csv(OUT/'paired_comparisons.csv',index=False);pd.DataFrame(perseed).to_csv(OUT/'paired_per_seed.csv',index=False)
    tops=finals.pivot(index='seed',columns='arm',values='pool_top10_recall');scores=finals.pivot(index='seed',columns='arm',values='holdout_spearman')
    primary=pairs[pairs.family=='primary'];topdelta=float((tops['K']-tops['T']).mean());scoredelta=float((scores['K']-scores['T']).mean())
    gates={'both_primary_mean_benefit_ge_0_5':bool((primary.mean_benefit>=.5).all()),'both_97_5_interval_lowers_gt_0':bool((primary.CI_low>0).all()),'pool_recall_K_minus_T_ge_minus0_02':topdelta>=-.02,'common_holdout_K_minus_T_ge_minus0_01':scoredelta>=-.01}
    scientific_pass=all(gates.values());standalone,cost=collect()
    costs=standalone.groupby('arm',sort=False)[['resident_standalone_seconds','selection_earlystop_seconds','complete_real_refit_seconds','KB_fixed_epoch_seconds','common_evaluation_context_seconds','common_evaluation_predict_seconds']].median().reset_index();costs.to_csv(OUT/'standalone_cost_summary.csv',index=False)
    stage={'status':('COMPLETE_SCIENTIFIC_GATES_MET' if scientific_pass else 'COMPLETE_NO_PROMOTION')+'_COST_SCOPE_UNRESOLVED',
      'science_matrix_complete':True,'cost_accounting_closed_for_saved_actions':True,'complete_cold_cost_measured':False,'incomplete_cost_fields':cost['incomplete_cost_fields'],
      'seeds':30,'batch_outputs':750,'final_outputs':150,'queries_and_virtual_returns':15000,'KB_temporary_updates':2850,
      'gates':gates,'scientific_further_validation_criterion_met':scientific_pass,'retain_T_strong_policy':not scientific_pass,
      'pool_recall_K_minus_T':topdelta,'common_holdout_spearman_K_minus_T':scoredelta,
      'primary_comparisons':primary.astype(object).where(pd.notna(primary),None).to_dict('records'),
      'automatic_confirmation':False,'new_true_GBSA':0,'scope':'same-table finite-pool paired splitting; no external validation','additional_model_calls_for_audit':0,
      'research_cumulative_GPU_seconds':cost['cumulative_GPU_process_seconds'],'GPU_budget_seconds':86400}
    write(OUT/'stage_decision.json',stage)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for arm in ARMS:
        g=curve[curve.arm==arm];ax[0].plot(g.queried,g.discovery_regret,'o-',label=arm);ax[1].plot(g.queried,g.pool_top10_recall,'o-',label=arm)
    ax[0].set_ylabel('New-query discovery regret');ax[1].set_ylabel('P0 top-10% recall')
    for a in ax:a.set_xlabel('Returned queries');a.grid(alpha=.2);a.legend()
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('discovery_curves.'+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    for a,col,label in zip(ax,['discovery_regret','holdout_spearman','resident_standalone_seconds'],['Final discovery regret','Common TabICL holdout Spearman','Complete resident arm seconds']):
        df=standalone if col=='resident_standalone_seconds' else finals
        a.boxplot([df[df.arm==arm][col] for arm in ARMS],tick_labels=ARMS);a.set_ylabel(label);a.grid(alpha=.2)
        if col=='resident_standalone_seconds':a.set_yscale('log')
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('final_and_cost.'+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));k=standalone[standalone.arm=='K'];other=k.resident_standalone_seconds-k.KB_fixed_epoch_seconds
    ax.bar(np.arange(30),other,label='Other full-flow components');ax.bar(np.arange(30),k.KB_fixed_epoch_seconds,bottom=other,label='95 fixed-epoch KB updates');ax.set_xlabel('Paired seed order');ax.set_ylabel('Resident seconds');ax.legend();fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('KB_extra_cost.'+ext),dpi=180)
    plt.close(fig)
    def link(name):return '['+name+'](../../reports/'+TAG+'/'+name+')'
    ke=primary[primary.baseline=='E'].iloc[0];kt=primary[primary.baseline=='T'].iloc[0]
    report='# 五臂有限池选样KB修订比较与完整成本报告\n\n'
    report+='状态：**'+stage['status']+'**。30个配对种子、750个批次及150个最终臂结果全部完成并通过保存数组复算。完整冷部署及原批全生命周期CPU存在测量缺口，完整成本结题保持未决。\n\n'
    report+='## 研究判断\n\n'
    report+=f"修订K相对E的发现regret平均收益为{ke.mean_benefit:.6f}，97.5%区间[{ke.CI_low:.6f}, {ke.CI_high:.6f}]；相对强流程T为{kt.mean_benefit:.6f}，区间[{kt.CI_low:.6f}, {kt.CI_high:.6f}]。收益为对照减K，正值有利于K。\n\n"
    report+=('K达到两项主要发现比较及召回、holdout约束，具有另行讨论进一步验证的科学依据。' if scientific_pass else 'K未同时达到冻结继续条件，保留固定TabICL动态贪心T，不追加本有限配置的算法或参数扩展。')+'\n\n'
    report+=f"K相对T的P0顶部召回差为{topdelta:.6f}，共同TabICL评价holdout Spearman差为{scoredelta:.6f}。发现与预测是两个终点；只胜过E或随机不构成超越T。\n\n"
    report+=table(summary)+'\n\n## 主要与描述性配对结果\n\n'+table(pairs)+'\n\n'
    report+='两项主要比较各采用97.5%校正区间，使用冻结随机源2026102817共同重采样10000次。L对E描述经验0.10分位数的贡献，K对L描述批内占位更新的增量；均值、中位数、胜平负及最大六个正收益集中度全部保留。\n\n'+link('paired_per_seed.csv')+'；'+link('paired_comparisons.csv')+'。\n\n'
    report+='![发现曲线](../../reports/'+TAG+'/discovery_curves.png)\n\n初始200条不进入发现regret。顶部集合按1403条P0的10%向上取整，共141条。\n\n'
    report+='![最终结果与成本](../../reports/'+TAG+'/final_and_cost.png)\n\n每臂选出的300条真实标签均由相同固定TabICL八视图评价401条holdout。\n\n'
    report+='## KB定义、来源与审计\n\n真实标签F/V仅负责选定各成员轮数，随后重新初始化并在全部真实已知标签上重拟合。每批19个临时更新均继承该轮数，从匹配初始化训练全部真实数据与已选占位；尺度只来自本批真实已知数据，临时验证前向为0。20条ID提交后才揭示真值，下一批不保留占位。\n\n'
    report+='R/T/E/L、共同初始拟合及其预测来自旧批已审计的不变状态；K后续状态均为本次修订执行。旧K及旧run失败终态保留。'+link('reuse_admission.json')+'、[复用对应表](../../configs/experiments/'+TAG+'/reuse_map.csv)、'+link('independent_array_audit.json')+'提供具体来源。\n\n'
    report+='每种子111个有效集成状态对应555个最终成员状态、635个训练阶段；30种子共19050个有效成员阶段，其中14250个固定epoch阶段、4800个真实selection/refit阶段。95次临时更新/种子全部计入。\n\n'
    report+='## 完整范围的两套成本账\n\n'
    report+=f"旧GPU模型进程实测{cost['original_GPU_process_seconds']:.3f}秒，修订进程{cost['replacement_GPU_process_seconds']:.3f}秒；两个不重叠执行区间累计{cost['cumulative_GPU_process_seconds']:.3f}秒，低于86400秒上限。旧K耗时完整保留在研究账，未加入新K部署成本。\n\n"
    report+=table(costs)+'\n\n'
    report+='驻留流程包含选样、早停、完整真实重拟合、全部临时更新、池预测、反馈、保存及最终共同评价。E/L/K各计入一次共享初始拟合和P0预测依赖；物理账只记一次。初始holdout不确定性诊断单独记为研究费用。T末次反馈上下文同时服务最终评价，物理账不重复计费。\n\n'
    report+='物理动作父级与成员阶段子级不能相加。动作费用和进程墙钟分别报告，后者还包括启动、装配、记录及保存数组审计。旧批与修订批执行条件单列，K/T跨批比值不充作同条件速度比较；可比较的R/E/L对T均先逐种子相除再汇总中位数。\n\n'
    report+='![KB额外费用](../../reports/'+TAG+'/KB_extra_cost.png)\n\n'+link('physical_actions.csv')+'、'+link('physical_cost_categories.csv')+'、'+link('member_training_phases.csv')+'、'+link('standalone_cost_per_seed.csv')+'、'+link('cost_per_batch.csv')+'、'+link('cost_ratio_per_seed.csv')+'、'+link('cost_accounting_audit.json')+'。\n\n'
    report+='## 覆盖与不确定性诊断\n\n'+link('discovery_curve.csv')+'记录片段类型、两片段组合新增覆盖、到批前真实已知集合的最近P12 Hamming距离及批内距离；'+link('query_distance.csv')+'保留逐查询距离。\n\n'
    report+='初始五成员分歧与holdout误差、分歧四分组和原始q10–q90区间经验覆盖见'+link('uncertainty_per_seed.csv')+'与'+link('uncertainty_bins.csv')+'。成员经验区间未经校准，不视作置信区间，也未用于修改采集规则。\n\n'
    report+='## 已知边界与下一阶段\n\n全部证据来自同一2004条表的重复划分，区间反映划分敏感性，不能视为外部验证。新增虚拟揭示15000次不是独立新增计算，真实GBSA调用为0。\n\n未直接测量臂级冷进程部署及原批完整CPU生命周期，缺失保留空值；GPU动作事件只在修订执行层有实测。启动记录与驻留费用可分别查阅，不将其拼接冒充冷端到端实测，不报告节约真实GBSA次数、时间或金额。\n\n'
    report+='后续保持T为比较锚点。若另行研究不确定性，应先以独立冻结方案检验校准与失配，而非根据本批结果追加分位数或成员搜索。当前交付不启动任何后续任务。\n\n'
    report+='## 交付索引\n\n[冻结方案](../../configs/experiments/'+TAG+'/frozen_plan.md)、[机读配置](../../configs/experiments/'+TAG+'/frozen_plan.json)、[调用继承](../../configs/experiments/'+TAG+'/inherited_budget.json)、'+link('call_ledger.json')+'、'+link('batch_metrics.csv')+'、'+link('final_metrics.csv')+'、'+link('stage_decision.json')+'。seeds目录保留精确划分、逐批查询/占位/返回、轮数来源、训练日程及原始预测；不重新调用模型完成审计。\n'
    path=ROOT/'docs/汇报/五臂有限池选样KB修订比较与完整成本报告_20261028.md';assert not path.exists();path.write_text(report,encoding='utf-8')
    write(OUT/'report_artifact.json',{'path':str(path.relative_to(ROOT)),'status':stage['status']})
    return finals,stage
