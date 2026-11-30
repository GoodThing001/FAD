"""Saved-record statistical and cost delivery without model imports."""
import time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,read,write,metrics


def markdown(frame):
    columns=list(frame.columns)
    values=[[f'{v:.6f}' if isinstance(v,float) else str(v) for v in row] for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(row)+' |' for row in values])


def bootstrap(values,draws):
    values=np.asarray(values,float);means=values[draws].mean(1)
    return {'mean':float(values.mean()),'median':float(np.median(values)),'CI_lower':float(np.quantile(means,.0125)),'CI_upper':float(np.quantile(means,.9875)),'wins':int((values>0).sum()),'ties':int((values==0).sum()),'losses':int((values<0).sum()),'win_rate':float((values>0).mean())}


def deliver(results,failure,runner_output):
    plan=read(CFG/'frozen_plan.json');schedule=read(OUT/'action_schedule.json');rows=[];costs=[];audit_failure=None
    for spec in schedule.values():
        folder=OUT/'actions'/spec['id']
        if (folder/'physical_process_cost.json').exists():
            c=read(folder/'physical_process_cost.json');resources=read(folder/'process_resources.json') if (folder/'process_resources.json').exists() else {}
            costs.append({k:v for k,v in c.items() if k not in ['resource_samples','argv']}|{'Torch_peak_allocated_GiB':resources.get('Torch_peak_allocated_GiB'),'Torch_peak_reserved_GiB':resources.get('Torch_peak_reserved_GiB')})
        if spec['stage']=='main' and (folder/'COMPLETE.json').exists():rows.append(read(folder/'metrics.json'))
    for history in ['original_P','recovery1_P']:
        old=read(OUT/'historical_failed_actions'/history/'physical_process_cost.json');old['action']='historical_failed_'+history;old['stage']='failed_inherited';old.pop('resource_samples',None);old.pop('argv',None);costs.append(old)
    frame=pd.DataFrame(rows);cost=pd.DataFrame(costs);frame.to_csv(OUT/'per_seed_metrics.csv',index=False);cost.to_csv(OUT/'physical_action_costs.csv',index=False)
    if failure is None:
        try:
            from .audit import audit_all
            audit_all(plan)
            assert len(frame)==180 and len(cost)==read(OUT/'expected_completion.json')['physical_action_rows'] and cost[cost.stage!='failed_inherited'].return_code.eq(0).all()
            assert abs(cost.full_cold_process_seconds.sum()-read(OUT/'call_ledger.json')['GPU_seconds'])<1e-5
        except BaseException as exc:
            audit_failure={'reason':repr(exc),'traceback':traceback.format_exc()};write(OUT/'audit_FAILED.json',audit_failure)
    complete=failure is None and audit_failure is None
    decision={'status':'COMPLETE' if complete else 'NOT_COMPLETE','scientific_matrix_completed_outputs':len(frame),'expected_main_outputs':180,'full_audit_complete':complete,'execution_failure':failure,'audit_failure':audit_failure,'cost_qualification':None,'confirmation_not_started':True,'finite_pool_T_unchanged':True,'round12':'CLOSED_FAILED_IMPLEMENTATION','data_scope':'same2004 sequence finite-table regression development; not new GBSA measurements'}
    summary=pd.DataFrame();pair_table=pd.DataFrame();cost_ratios=pd.DataFrame();qualifications=[]
    if complete:
        summary=frame.groupby(['phase','flow'],sort=False)[['spearman','top10_recall','best10_regret','MAE','RMSE']].mean().reset_index();summary.to_csv(OUT/'summary_metrics.csv',index=False)
        rng=np.random.default_rng(plan['bootstrap']['logical_seed']);draws=rng.integers(0,30,size=(10000,30));np.savez_compressed(OUT/'bootstrap_resampling.npz',paired_seed_indices=draws)
        pairs=[];deltas=[]
        for phase in ['random','group']:
            sub=frame[frame.phase==phase]
            for left,right in [('P','T'),('C','T'),('P','C')]:
                a=sub[sub.flow==left].set_index('seed').sort_index();b=sub[sub.flow==right].set_index('seed').sort_index();assert a.index.equals(b.index) and len(a)==30
                values=a.spearman.to_numpy()-b.spearman.to_numpy();record={'phase':phase,'comparison':left+'-'+right,'role':'primary' if right=='T' else 'representation_diagnostic','n_paired_seeds':30,'confidence':.975,**bootstrap(values,draws),'top10_recall_delta':float((a.top10_recall-b.top10_recall).mean()),'best10_regret_increase':float((a.best10_regret-b.best10_regret).mean())};pairs.append(record)
                for i,seed in enumerate(a.index):deltas.append({'phase':phase,'comparison':left+'-'+right,'seed':int(seed),'spearman_delta':float(values[i]),'top10_recall_delta':float(a.loc[seed,'top10_recall']-b.loc[seed,'top10_recall']),'best10_regret_increase':float(a.loc[seed,'best10_regret']-b.loc[seed,'best10_regret'])})
        pair_table=pd.DataFrame(pairs);pair_table.to_csv(OUT/'paired_comparisons.csv',index=False);pd.DataFrame(deltas).to_csv(OUT/'paired_seed_deltas.csv',index=False)
        ratio_rows=[]
        for phase in ['random','group']:
            sub=cost[(cost.stage=='main')&(cost.phase==phase)].pivot(index='seed',columns='flow',values='full_cold_process_seconds')
            for seed,row in sub.iterrows():
                for flow in ['P','C']:ratio_rows.append({'phase':phase,'seed':int(seed),'candidate':flow,'candidate_cold_seconds':row[flow],'T_cold_seconds':row['T'],'candidate_over_T':row[flow]/row['T'],'hardware':str(plan['admitted_hardware']),'cache_scope':'fresh process and context; OS page cache not cleared'})
        cost_ratios=pd.DataFrame(ratio_rows);cost_ratios.to_csv(OUT/'per_seed_cold_cost_ratios.csv',index=False)
        standalone=cost[cost.stage=='main'].copy();standalone.to_csv(OUT/'standalone_main_cold_costs.csv',index=False)
        cold=cost[cost.stage=='cold'];cold.to_csv(OUT/'designated_cold_end_to_end.csv',index=False)
        for flow in ['P','C']:
            r=pair_table[(pair_table.phase=='random')&(pair_table.comparison==flow+'-T')].iloc[0];g=pair_table[(pair_table.phase=='group')&(pair_table.comparison==flow+'-T')].iloc[0]
            tests={'random_mean_delta_at_least_005':bool(r['mean']>=.005),'random_CI_positive':bool(r.CI_lower>0),'random_win_rate_at_least60percent':bool(r.win_rate>=.6),'random_recall_noninferiority':bool(r.top10_recall_delta>=-.01),'random_regret_noninferiority':bool(r.best10_regret_increase<=.5),'group_spearman_noninferiority':bool(g['mean']>=-.01),'group_recall_noninferiority':bool(g.top10_recall_delta>=-.02),'group_regret_noninferiority':bool(g.best10_regret_increase<=1.)}
            median=float(cost_ratios[(cost_ratios.phase=='random')&(cost_ratios.candidate==flow)].candidate_over_T.median());single=float(cold[(cold.flow==flow)&(cold.query_rows==1)].full_cold_process_seconds.max());batch=float(cold[(cold.flow==flow)&(cold.query_rows==401)].full_cold_process_seconds.max());mean=float(summary[(summary.phase=='random')&(summary.flow==flow)].spearman.iloc[0])
            ct={'median_cold_ratio_at_most50':median<=50,'cold_single_at_most60s':single<=60,'cold401_at_most60s':batch<=60};q={'flow':flow,'scientific_gates':tests,'scientific_benefit_qualified':all(tests.values()),'cost_gates':ct,'cost_qualified':all(ct.values()),'median_random_per_seed_cold_ratio':median,'maximum_designated_single_cold_seconds':single,'maximum_designated401_cold_seconds':batch,'random_mean_spearman':mean,'confirmation_request_eligible':all(tests.values()) and all(ct.values()) and mean>=.6,'confirmation_started':False};qualifications.append(q)
        decision.update(status='COMPLETE_DEVELOPMENT',candidates=qualifications,cost_qualification='FULL_MEASURED_NEW_PROCESS_CONTEXT_COSTS',scientific_selection_scope='both fixed inputs reported; no outer-test selection of representation')
        distance=[];predrows=[]
        for row in rows:
            f=OUT/'actions'/row['action'];z=np.load(f/'input_indices_and_truth.npz');p=np.load(f/'original/prediction.npz')['prediction'];a=z['test_codes'];b=z['train_codes'];dist=(a[:,None,:]!=b[None,:,:]).sum(-1).min(1);seen=np.array([any(np.array_equal(v[:5],u[:5]) for u in b) for v in a])
            for j in range(len(p)):predrows.append({'phase':row['phase'],'seed':row['seed'],'flow':row['flow'],'canonical_index':int(z['test'][j]),'candidate_id':str(z['candidate_id'][j]),'truth':float(z['truth'][j]),'prediction':float(p[j]),'nearest_train_Hamming12':int(dist[j]),'first_fragment_seen':bool(seen[j])})
            masks={'distance1':dist==1,'distance2':dist==2,'distance_ge3':dist>=3,'first_fragment_seen':seen,'first_fragment_unseen':~seen}
            for name,mask in masks.items():
                n=int(mask.sum());rho=None
                if n>=20 and np.ptp(z['truth'][mask])>0 and np.ptp(p[mask])>0:
                    from scipy.stats import rankdata,pearsonr
                    rho=float(pearsonr(rankdata(z['truth'][mask]),rankdata(p[mask]))[0])
                distance.append({'phase':row['phase'],'seed':row['seed'],'flow':row['flow'],'stratum':name,'n_test':n,'spearman':rho,'correlation_minimum_rows':20})
        pd.DataFrame(predrows).to_csv(OUT/'per_sample_predictions.csv.gz',index=False,compression='gzip');dist_frame=pd.DataFrame(distance);dist_frame.to_csv(OUT/'distance_stratification_per_seed.csv',index=False)
        dist_frame.groupby(['phase','flow','stratum']).agg(mean_test_rows=('n_test','mean'),eligible_seed_count=('spearman','count'),mean_seed_spearman=('spearman','mean')).reset_index().to_csv(OUT/'distance_stratification_summary.csv',index=False)
        _plots(frame,pair_table,cost_ratios)
    write(OUT/'stage_decision.json',decision)
    ledger=read(OUT/'call_ledger.json');limits=read(CFG/'limits.json');totals={'model_process_wall_seconds':float(cost.full_cold_process_seconds.sum()) if len(cost) else None,'full_child_CPU_seconds':float(cost.full_child_CPU_seconds.sum()) if len(cost) and cost.full_child_CPU_seconds.notna().all() else None,'task_elapsed_seconds':time.time()-limits['started_unix'],'GPU_ledger_seconds':ledger['GPU_seconds'],'max_sampled_GPU_process_GiB':float(cost.peak_GPU_process_GiB_sampled.max()) if len(cost) else None,'max_sampled_tree_RSS_GiB':float(cost.peak_tree_RSS_GiB_sampled.max()) if len(cost) else None,'contexts_and_predicts':ledger,'shared_asset_download_seconds':read(OUT/'asset_weight_receipt.json').get('wall_seconds'),'environment_prepare_seconds':read(OUT/'environment_lock.json').get('environment_prepare_seconds',read(OUT/'environment_lock.json').get('wall_seconds')),'CPU_record_verification_wall_seconds':read(OUT/'cpu_environment_verification/execution_receipt.json')['wall_seconds'],'CPU_record_verification_child_CPU_seconds':read(OUT/'cpu_environment_verification/execution_receipt.json')['child_CPU_seconds'],'inherited_model_process_seconds':read(CFG/'inherited_ledger.json')['GPU_seconds'],'new_model_process_seconds':ledger['GPU_seconds']-read(CFG/'inherited_ledger.json')['GPU_seconds'],'actual_hardware':plan['admitted_hardware'],'cost_components_nested_not_additive':True,'failed_action_costs_included':True,'other_hardware_used':False,'historical_failed_research_costs':'preserved in original round12,round15,round16,KB packages; not a reset or fabricated zero; independent current task budget'};write(OUT/'cost_totals.json',totals)
    report=ROOT/'docs/汇报/独立TabPFN35原生回归与TabICL对照报告_20261028_续跑2.md';assert not report.exists(),'preserve existing report'
    header='# 独立TabPFN‑3.5 Base原生回归与TabICL对照\n\n'
    body=f"状态：**{decision['status']}**。当前数据为2004条149nt序列，目标独立gbsa最小化。主矩阵已保存{len(frame)}/180份预测；累计上下文尝试{ledger['contexts_attempted']}/221，预测尝试{ledger['predicts_attempted']}/227，逻辑视图计费{ledger['logical_views_charged']}/1816。\n\n"
    if complete:
        body+='## 排序与顶部发现\n\n'+markdown(summary)+'\n\n随机和第一片段分组分别按30个精确配对划分汇总。重复出现的序列没有当作独立测试观测。\n\n## 配对比较\n\n'+markdown(pair_table)+'\n\n区间为10000次完整配对种子重采样的97.5%percentile区间，两项主要比较保持原多重比较口径。P−C仅为表示诊断。\n\n## 科学收益、成本资格与后续身份\n\n'
        for q in qualifications:body+=f"- {q['flow']}：科学收益门槛{'通过' if q['scientific_benefit_qualified'] else '未通过'}；成本资格{'通过' if q['cost_qualified'] else '未通过'}；随机平均Spearman {q['random_mean_spearman']:.6f}；确认申请资格{'具备' if q['confirmation_request_eligible'] else '不具备'}。冷成本比中位数{q['median_random_per_seed_cold_ratio']:.4f}，单条/401条预定冷流程最大值{q['maximum_designated_single_cold_seconds']:.3f}/{q['maximum_designated401_cold_seconds']:.3f}秒。\n"
        body+='\n原生回归证据不自动证明选样收益；当前有限池TabICL动态贪心T保持不变。没有启动确认。\n\n![逐种子排序](../../reports/tabpfn35_native_recovery2_20261028/spearman.png)\n\n![完整冷成本比](../../reports/tabpfn35_native_recovery2_20261028/cost_ratios.png)\n\n'
    else:body+='## 未完成范围\n\n'+str((failure or audit_failure or {}).get('reason'))+'。缺失单元不填0，不计算不完整矩阵的总体收益或晋级结论。失败日志、已完成预测和累计调用保留。\n\n'
    body+='## 接口与隔离\n\n固定软件9.0.0、官方提交c70b6ef0488858d32244c52222abfc0c5be207d6、唯一Base权重及固定仓库revision。P12明确数值；C12显式12列类别，类别字典仅由每次训练部分拟合，未知类别编码−1。8视图FP32、无微调。每个动作使用独立上下文；训练统计、类别字典与权重在查询变化前后核对，原尺度均值从保存的视图和分布桶数组独立复算。\n\n官方来源：[固定源码](https://github.com/PriorLabs/TabPFN/tree/c70b6ef0488858d32244c52222abfc0c5be207d6)、[固定模型仓库](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)。权重可公开直接访问，不需要人工账户操作。\n\n## 完整成本与资源\n\n'+markdown(pd.DataFrame([{k:v for k,v in totals.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}]))+'\n\n每个主单元均在新进程中读取数据和通用权重、编码、建立训练上下文、预测并保存，进程启动和退出计入完整冷墙钟。共享服务器的操作系统文件缓存没有清除；该口径指进程与上下文冷启动。逐种子候选/T比值再取中位数，未使用比值之和或均值时间之比。三预定随机种子的单条与401条冷部署另有18个完整动作。阶段内部计时从属于进程总时长，不重复相加；单GPU顺序运行，独立重复/合成预检/计时分列。缺失项保持null。准备、资产、失败、主开发及审计账单独保存。\n\n## 材料与适用范围\n\n- [冻结方案](../../configs/experiments/tabpfn35_native_recovery2_20261028/frozen_plan.json)与[精确划分](../../configs/experiments/tabpfn35_native_recovery2_20261028/shared_outer_splits.json)。\n- [逐种子指标](../../reports/tabpfn35_native_recovery2_20261028/per_seed_metrics.csv)、[物理动作成本](../../reports/tabpfn35_native_recovery2_20261028/physical_action_costs.csv)、[累计调用账](../../reports/tabpfn35_native_recovery2_20261028/call_ledger.json)。\n- [机读阶段决定](../../reports/tabpfn35_native_recovery2_20261028/stage_decision.json)，逐动作证据位于reports/tabpfn35_native_recovery2_20261028/actions/。\n\n第十二轮仍为CLOSED_FAILED_IMPLEMENTATION；五臂KB比较及其未决成本保持原结论。此处仅为当前同表数据的代理回归开发，不是100新种子确认，不评估新序列或真实实验收益。\n'
    report.parent.mkdir(parents=True,exist_ok=True);report.write_text(header+body,encoding='utf-8')
    (OUT/'README.md').write_text('# 独立TabPFN35原生回归\n\n状态：'+decision['status']+'。\n\n[中文报告](../../docs/汇报/'+report.name+')；冻结配置在configs/experiments/'+OUT.name+'；actions/保留全部上下文、训练统计、预测视图和成本。资产仅引用一个通用权重，不在每份状态复制。\n',encoding='utf-8')
    write(OUT/('COMPLETE.json' if complete else 'NOT_COMPLETE.json'),decision)
    Path(runner_output).parent.mkdir(parents=True,exist_ok=True);frame.to_csv(runner_output,index=False)
    return decision


def _plots(frame,pairs,ratios):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,phase in zip(axes,['random','group']):
        for flow,color in [('T','#333333'),('P','#0072B2'),('C','#D55E00')]:
            v=frame[(frame.phase==phase)&(frame.flow==flow)].sort_values('seed');ax.plot(range(1,31),v.spearman,label=flow,color=color,alpha=.75)
        ax.set(xlabel='Paired seed index',ylabel='Test Spearman',title=phase);ax.legend()
    fig.savefig(OUT/'spearman.png',dpi=180);fig.savefig(OUT/'spearman.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for flow,color in [('P','#0072B2'),('C','#D55E00')]:
        v=ratios[(ratios.phase=='random')&(ratios.candidate==flow)].sort_values('seed');ax.plot(range(1,31),v.candidate_over_T,label=flow+'/T',color=color)
    ax.axhline(50,color='black',ls='--',label='Cost gate');ax.set(xlabel='Paired random seed index',ylabel='Full cold process cost ratio');ax.legend();fig.savefig(OUT/'cost_ratios.png',dpi=180);fig.savefig(OUT/'cost_ratios.svg');plt.close(fig)
