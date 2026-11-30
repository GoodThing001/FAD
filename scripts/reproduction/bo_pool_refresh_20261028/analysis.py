"""Seed-level paired results, uncalibrated uncertainty diagnosis and Chinese delivery."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from .common import ROOT,OUT,CFG,ARMS,TAG,read,write

def table(frame):
    if frame.empty:return '暂无已完成记录。'
    f=frame.copy()
    for k in f:
        if pd.api.types.is_float_dtype(f[k]):f[k]=f[k].map(lambda v:'—' if pd.isna(v) else f'{v:.6f}')
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in f.itertuples(index=False,name=None))

def paired(a,b,draw):
    delta=np.asarray(a)-np.asarray(b);boot=delta[draw].mean(1);positive=np.sort(delta[delta>0])[::-1]
    return {'mean_benefit':float(delta.mean()),'median_benefit':float(np.median(delta)),
      'CI_low':float(np.quantile(boot,.0125)),'CI_high':float(np.quantile(boot,.9875)),
      'wins':int((delta>1e-12).sum()),'ties':int((abs(delta)<=1e-12).sum()),'losses':int((delta< -1e-12).sum()),
      'largest6_positive_share_of_positive_sum':float(positive[:6].sum()/positive.sum()) if positive.sum()>0 else None,
      'largest6_positive_share_of_net_sum':float(positive[:6].sum()/delta.sum()) if delta.sum()>0 else None}

def summarize(status):
    p=read(CFG/'frozen_plan.json');scope=read(OUT/'stage_scope.json');complete=status=='DONE_FINITE_POOL_DEVELOPMENT'
    final=[];batches=[];diagnostics=[];bins=[];seedcost=[]
    for seed in p['seeds']:
        folder=OUT/'seeds'/str(seed)
        if not (folder/'COMPLETE.json').exists():continue
        seedrecord=read(folder/'COMPLETE.json');seedcost.append({'seed':seed,'wall_seconds':seedrecord['wall_seconds'],'CPU_seconds':seedrecord['CPU_seconds']})
        for arm in ARMS:
            row=read(folder/arm/'final.json');record={k:v for k,v in row.items() if k!='holdout'}
            record.update({'holdout_'+k:v for k,v in row['holdout'].items()})
            record['resident_standalone_flow_seconds']=row['arm_physical_wall_seconds']+(row['shared_initial_dependency_seconds'] or 0.)
            final.append(record)
            for batch in range(1,6):batches.append(read(folder/arm/f'batch{batch}'/'metrics.json'))
        raw=np.load(folder/'initial_uncertainty_holdout/predictions.npz')['members'];z=np.load(folder/'initial_uncertainty_holdout/evaluation_only.npz')
        mean=raw.mean(0);disagreement=raw.std(0);error=abs(mean-z['truth']);lo,hi=np.quantile(raw,[.1,.9],axis=0,method='linear')
        diagnostics.append({'seed':seed,'error_disagreement_spearman':float(pearsonr(rankdata(disagreement),rankdata(error))[0]) if np.ptp(disagreement)>0 and np.ptp(error)>0 else None,
          'q10_q90_empirical_coverage':float(np.mean((z['truth']>=lo)&(z['truth']<=hi))),
          'mean_q10_q90_width':float(np.mean(hi-lo)),'mean_absolute_error':float(error.mean())})
        order=np.lexsort((z['candidate_id'],disagreement))
        for i,part in enumerate(np.array_split(order,4)):
            bins.append({'seed':seed,'disagreement_bin':i+1,'rows':len(part),'mean_disagreement':float(disagreement[part].mean()),
              'mean_absolute_error':float(error[part].mean()),'q10_q90_coverage':float(np.mean((z['truth'][part]>=lo[part])&(z['truth'][part]<=hi[part])))})
    finals=pd.DataFrame(final);batchframe=pd.DataFrame(batches);diagnostic=pd.DataFrame(diagnostics)
    finals.to_csv(OUT/'final_per_seed.csv',index=False);batchframe.to_csv(OUT/'batch_per_seed.csv',index=False)
    diagnostic.to_csv(OUT/'uncertainty_per_seed.csv',index=False);pd.DataFrame(bins).to_csv(OUT/'uncertainty_bins.csv',index=False)
    pd.DataFrame(seedcost).to_csv(OUT/'complete_seed_cost.csv',index=False)
    ledger=read(OUT/'call_ledger.json') if (OUT/'call_ledger.json').exists() else {'counts':{}}
    gate=read(OUT/'precheck_budget_gate.json') if (OUT/'precheck_budget_gate.json').exists() else None
    cost=read(OUT/'model_stage_cost.json')
    figures='';pairs=pd.DataFrame();decision={'status':status,'complete_seeds':scope['complete_seeds'],'worth_further_validation':None,
      'new_GBSA':0,'automatic_confirmation':False,'candidate_search':False,'scope':'same-table finite-pool offline adaptation; no new candidates outside 2004'}
    if complete:
        assert len(finals)==150 and len(batchframe)==750
        summary=finals.groupby('arm',sort=False)[['discovery_regret','pool_top10_recall','cumulative_best_gbsa','holdout_spearman','holdout_top10_recall','holdout_best10_regret','holdout_mae','holdout_rmse']].mean().reset_index()
        curve=batchframe.groupby(['arm','queried'],sort=False)[['discovery_regret','pool_top10_recall','mean_nearest_hamming','cumulative_new_first_fragments']].mean().reset_index()
        summary.to_csv(OUT/'final_summary.csv',index=False);curve.to_csv(OUT/'discovery_curve.csv',index=False)
        draw=np.random.default_rng(p['bootstrap_seed']).integers(0,30,size=(10000,30));np.save(OUT/'bootstrap_draws.npy',draw)
        wide=finals.pivot(index='seed',columns='arm',values='discovery_regret').sort_index();records=[]
        for candidate,baseline,family in [('K','E','primary'),('K','T','primary'),('L','E','descriptive'),('K','L','descriptive'),('E','T','descriptive')]:
            row=paired(wide[baseline],wide[candidate],draw);row.update(candidate=candidate,baseline=baseline,family=family,
              interval_scope='97.5% Bonferroni primary' if family=='primary' else '97.5% descriptive; no promotion claim')
            records.append(row)
        pairs=pd.DataFrame(records);pairs.to_csv(OUT/'paired_comparisons.csv',index=False)
        scores=finals.pivot(index='seed',columns='arm',values='holdout_spearman');tops=finals.pivot(index='seed',columns='arm',values='pool_top10_recall')
        primary=pairs[pairs.family=='primary'];passes=bool((primary.mean_benefit>=.5).all() and (primary.CI_low>0).all() and (tops.K-tops.T).mean()>=-.02 and (scores.K-scores.T).mean()>=-.01)
        decision.update(worth_further_validation=passes,pool_top10_K_minus_T=float((tops.K-tops.T).mean()),
          holdout_T_evaluator_spearman_K_minus_T=float((scores.K-scores.T).mean()),primary_comparisons=primary.to_dict('records'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for arm in ARMS:
            block=curve[curve.arm==arm];axes[0].plot(block.queried,block.discovery_regret,'o-',label=arm);axes[1].plot(block.queried,block.pool_top10_recall,'o-',label=arm)
        axes[0].set_ylabel('New-query discovery regret (lower better)');axes[1].set_ylabel('P0 top-10% recall')
        for ax in axes:ax.set_xlabel('Returned queries');ax.grid(alpha=.2);ax.legend()
        fig.tight_layout()
        for extension in ['png','svg']:fig.savefig(OUT/('discovery_curves.'+extension),dpi=180)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4));values=[finals[finals.arm==arm].resident_standalone_flow_seconds for arm in ARMS]
        ax.boxplot(values,tick_labels=ARMS);ax.set_yscale('log');ax.set_ylabel('Resident complete arm flow seconds');ax.grid(alpha=.2);fig.tight_layout()
        for extension in ['png','svg']:fig.savefig(OUT/('complete_cost.'+extension),dpi=180)
        plt.close(fig)
        figures='![五臂发现曲线](../../reports/'+TAG+'/discovery_curves.png)\n\n曲线分别显示新增查询带来的发现regret与P0顶部召回，初始200条不进入发现regret。发现能力与共同holdout预测指标分别解释。\n\n![完整成本](../../reports/'+TAG+'/complete_cost.png)\n\n各臂完整驻留流程含选样、反馈和最终共同评价；E/L/K各自完整计入共享初始依赖。对数纵轴仅用于展示成本跨度，整批物理墙钟不由这些独立部署费用求和。\n'
    else:
        summary=finals[['seed','arm','discovery_regret','pool_top10_recall','holdout_spearman','resident_standalone_flow_seconds']] if not finals.empty else finals
        decision.update(stop_reason=scope['failure'],remaining_seeds=[s for s in p['seeds'] if not (OUT/'seeds'/str(s)/'COMPLETE.json').exists()],
          only_next_proposal='另行讨论30种子、5批×20条的近似KB：每5条占位后才重拟合一次（每批3次），需新方案与单独授权；本批不执行')
    write(OUT/'stage_decision.json',decision)
    costs=finals[['seed','arm','selection_fit_seconds','selection_predict_seconds','common_evaluation_context_seconds','common_evaluation_predict_seconds','T_evaluation_context_reused_from_final_feedback','shared_initial_dependency_seconds','arm_physical_wall_seconds','resident_standalone_flow_seconds']] if not finals.empty else finals
    costs.to_csv(OUT/'complete_cost_per_seed.csv',index=False)
    path=ROOT/'docs/汇报/深度集成不确定性与TabICL贪心有限池离线比较_20261028.md'
    assert not path.exists(),'preserve_existing_report'
    text='# 深度集成不确定性选样与TabICL贪心的有限池离线比较\n\n'
    text+=f"状态：**{status}**。完成{scope['complete_seeds']}/30个种子；原计划五臂、每臂5批×20条。唯一数据为fad_latest_20261021的2004条149nt，独立gbsa最小化。\n\n"
    text+='## 研究判断与完成范围\n\n'
    text+=('完整开发按两项主要比较及召回、holdout约束判定，值得下一轮验证：**'+str(decision['worth_further_validation'])+'**。即使满足条件，本轮也不自动启动确认或新计算。\n\n') if complete else '本批未完整完成，不计算不完整正式均值、不进行晋级判定。逐种子观察仅记录完成范围，不代替30种子比较。\n\n停止原因：'+str(scope['failure'])+'。\n\n'
    if gate:text+='预算预检：\n\n```json\n'+json.dumps(gate,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+=table(summary)+'\n\n'+figures+'\n## 预定配对结果\n\n'+(table(pairs) if complete else '未达到完整30种子矩阵，不生成主要配对结论。')+'\n\n'
    text+='收益为对照最终发现regret减K，正值有利。两项主要比较按完整种子共同重采样10000次，各用双侧97.5%区间；中位数、胜平负及最大六个正收益种子的集中度保留在配对表。\n\n'
    text+='## 不确定性与共同holdout\n\n'+('五个选样臂最终均由各自300条真实标签建立相同固定TabICL八视图评价上下文；T直接复用最后一次反馈后的同规格上下文。评价不反向影响选样。初始集成仅对隔离holdout进行一次诊断，分歧误差关系、分歧四分组及q10–q90原始区间经验覆盖见uncertainty_per_seed.csv和uncertainty_bins.csv。五成员经验区间未经校准，不能称95%置信区间。\n\n')
    text+='## 完整成本与调用\n\n模型进程墙钟实测'+f"{cost['wall_seconds']:.3f}秒，完整树RSS峰值{cost['peak_tree_RSS_GiB']:.3f}GiB，完整GPU进程NVML峰值{cost['peak_GPU_process_NVML_GiB']:.3f}GiB。\n\n"
    text+='```json\n'+json.dumps(ledger,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+='逐成员selection/refit分别记录epoch、更新、曝光、验证轨迹和成本；KB临时重拟合95次/种子全部计入。物理共享初始集成只发生一次，独立流程成本各计入一次依赖。resident_standalone_flow_seconds为驻留模型完整臂墙钟加共享依赖；权重加载、环境启动单列于runtime_startup.json及model_stage_cost.json，未伪装为直接冷进程端到端计时。并行墙钟不相加；本批单GPU串行，CPU辅助上限2。缺失项不填0。\n\n'
    text+='## 来源与方法边界\n\n[冻结方案](../../configs/experiments/'+TAG+'/frozen_plan.md)、[机读配置](../../configs/experiments/'+TAG+'/frozen_plan.json)、[范围决定](../../reports/'+TAG+'/stage_decision.json)、[独立数组审计](../../reports/'+TAG+'/independent_array_audit.json)与逐种子、逐批、成本CSV保留完整证据。\n\n'
    text+='参考[Kelvin等论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12956344/)的经验分位数采集和批内预测占位思想，并核对[作者采集源码](https://github.com/Self-Organizing-Systems-TU-Darmstadt/NANDRiboswitchDesignByBayesOpt/blob/main/bayesian_optimization/acquisition_functions.py)。本轮固定五成员P12 MLP、MSE与0.10线性分位数，是面向独立gbsa最小化的机制适配，与作者编码器、集成规模、离散分位实现和体内目标不同，不是完整论文复现。\n\n'
    text+='本轮是有限池离线适配，未验证2004条以外的新候选。同表重复划分不构成独立外部验证，不改变0.60阶段条件。深度集成代理与TabICL的模型差异、LCB相对均值的变化及KB的批内作用分别由E−T、L−E和K−L描述，不混为单一不确定性收益。\n\n'
    if not complete:text+='## 唯一下一步建议\n\n'+decision['only_next_proposal']+'。未完成矩阵、原预算和全部负结果保留。\n'
    path.write_text(text,encoding='utf-8');write(OUT/'report_artifact.json',{'path':str(path.relative_to(ROOT)).replace('\\','/'),'status':status})
