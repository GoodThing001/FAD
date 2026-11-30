"""Independently reconcile recovered predictions, decisions and physical costs."""
import json
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr

ROOT=Path(__file__).resolve().parents[1]
TAG='spearman_jenga_20261110_r1'
OUT=ROOT/'reports'/TAG
CFG=ROOT/'configs/experiments'/TAG
EV=ROOT/'evidence'/TAG
ARMS=('P_B','K_SITE','K_JENGA')
TASKS=('OLD','NEW','A_GROUP')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def fmt(x,digits=6,signed=False):
    if x is None or pd.isna(x):return 'null'
    return format(float(x),('+' if signed else '')+'.'+str(digits)+'f')


def main():
    started,cpu=time.perf_counter(),time.process_time()
    assert not (OUT/'delivery_complete.json').exists(),'Already delivered'
    assert (ROOT/'runs'/TAG/'DONE').is_file(),'Numerical run incomplete'
    receipt=read(EV/'delivery_receipt.json')
    assert receipt['status']=='COMPLETE'
    plan,splits=read(CFG/'frozen_plan.json'),read(CFG/'splits.json')
    decision=read(OUT/'execution_complete.json')
    assert decision['status'].startswith('COMPLETE_') and not decision['confirmation_authorized']
    assert read(OUT/'development_audit.json')['status']=='PASS'
    assert read(OUT/'repeat_audit.json')['status']=='PASS'
    assert read(OUT/'synthetic_saved_array_audit.json')['status']=='PASS'
    from scripts.reproduction.spearman_relations_20261109_r1.protocol import load_data
    frame,codes=load_data()
    truth=frame.gbsa.to_numpy()
    ids=frame.candidate_id.to_numpy(dtype=str)
    metric_names=('spearman','top10_recall','best10_regret','MAE','RMSE')
    metrics=pd.read_csv(OUT/'development_metrics.csv')
    paired=pd.read_csv(OUT/'development_paired.csv')
    independent=[]
    record_costs=[]
    samples=0
    for phase in ('development','repeat'):
        for spec in splits[phase]:
            train,test=np.asarray(spec['train']),np.asarray(spec['test'])
            assert not np.intersect1d(train,test).size
            if spec['task']=='A_GROUP':
                assert not set(frame.A.iloc[train])&set(frame.A.iloc[test])
            for arm in ARMS:
                folder=OUT/'units'/phase/spec['task']/str(spec['seed'])/arm
                with np.load(folder/'predictions.npz') as a:
                    assert np.array_equal(a['train'],train) and np.array_equal(a['test'],test)
                    assert np.array_equal(a['truth'],truth[test]) and np.array_equal(a['test_ids'],ids[test])
                    pred=a['prediction']
                y=truth[test]
                assert pred.shape==y.shape and np.isfinite(pred).all()
                top=np.lexsort((ids[test],y))
                selected=np.lexsort((ids[test],pred))
                n=math.ceil(len(y)/10)
                values=dict(spearman=float(pearsonr(rankdata(y),rankdata(pred)).statistic),
                            top10_recall=len(set(top[:n])&set(selected[:n]))/n,
                            best10_regret=float(y[selected[:10]].min()-y.min()),
                            MAE=float(np.mean(np.abs(y-pred))),RMSE=float(np.mean((y-pred)**2)**.5))
                saved=read(folder/'complete.json')
                assert all(np.isclose(values[k],saved['metrics'][k],atol=1e-12,rtol=1e-12) for k in metric_names)
                if phase=='development':
                    independent.append(dict(task=spec['task'],seed=spec['seed'],arm=arm,**values))
                    samples+=len(test)
                cost=read(folder/'cost.json')
                assert cost['status']=='COMPLETE' and cost['wall_seconds']>0
                queries=cost['queries']
                record_costs.append(dict(phase=phase,task=spec['task'],seed=spec['seed'],arm=arm,
                     unit_wall_seconds=cost['wall_seconds'],CPU_seconds=cost['cpu_seconds'],
                     fit_wall_seconds=cost['fit']['wall_seconds'],fit_CUDA_seconds=cost['fit']['CUDA_seconds'],
                     predict_wall_seconds=sum(q['model_predict_seconds'] if arm=='P_B' else q['wall_seconds'] for q in queries.values()),
                     predict_CUDA_seconds=sum(q['model_predict_CUDA_seconds'] if arm=='P_B' else q['CUDA_seconds'] for q in queries.values()),
                     peak_reserved_bytes=cost['peak_reserved_bytes']))
    check=pd.DataFrame(independent).sort_values(['task','seed','arm']).reset_index(drop=True)
    assert len(check)==270
    reported=metrics.sort_values(['task','seed','arm']).reset_index(drop=True)
    assert check[['task','seed','arm']].equals(reported[['task','seed','arm']])
    assert np.allclose(check[list(metric_names)],reported[list(metric_names)],atol=1e-12,rtol=1e-12)
    paired_checked=[]
    for i,task in enumerate(TASKS):
        seeds=sorted(check.loc[check.task==task,'seed'].unique())
        draws=np.random.default_rng(plan['bootstrap_seed']+i).integers(0,30,size=(20000,30))
        for arm,baseline in [('K_JENGA','P_B'),('K_JENGA','K_SITE'),('K_SITE','P_B')]:
            a=check[(check.task==task)&(check.arm==arm)].set_index('seed').loc[seeds]
            b=check[(check.task==task)&(check.arm==baseline)].set_index('seed').loc[seeds]
            for metric in metric_names:
                delta=a[metric].to_numpy()-b[metric].to_numpy()
                low,high=np.quantile(delta[draws].mean(1),[.025,.975])
                row=paired[(paired.task==task)&(paired.arm==arm)&(paired.baseline==baseline)&(paired.metric==metric)].iloc[0]
                assert np.allclose([row['mean'],row['median'],row['low'],row['high']],
                                   [delta.mean(),np.median(delta),low,high],atol=1e-12,rtol=1e-12)
                assert [row.wins,row.ties,row.losses]==[(delta>1e-12).sum(),(abs(delta)<=1e-12).sum(),(delta<-1e-12).sum()]
                paired_checked.append(dict(task=task,arm=arm,baseline=baseline,metric=metric))
    principal=paired[(paired.arm=='K_JENGA')&(paired.baseline=='P_B')].set_index(['task','metric'])
    old=principal.loc[('OLD','spearman')]
    gates=dict(old_mean=bool(old['mean']>=.01),old_ci=bool(old.low>0),old_wins=bool(old.wins>=18))
    for task in TASKS:
        if task!='OLD':gates[task+'_sp']=bool(principal.loc[(task,'spearman'),'low']>=-.01)
        gates[task+'_recall']=bool(principal.loc[(task,'top10_recall'),'mean']>=-.01)
        gates[task+'_regret']=bool(principal.loc[(task,'best10_regret'),'mean']<=.5)
    assert gates==decision['gates']['K_JENGA']['checks']
    assert all(gates.values())==decision['gates']['K_JENGA']['eligible']
    calls=read(OUT/'development_calls.json')
    assert calls==plan['caps']
    processes=read(OUT/'process_costs.json')
    assert len(processes)==12 and all(p['exit_code']==0 and p['failure'] is None for p in processes)
    physical_wall=sum(p['wall_seconds'] for p in processes)
    assert np.isclose(physical_wall,decision['model_process_wall_seconds'],atol=1e-8)
    assert physical_wall<=plan['model_stage_seconds'] and decision['active_elapsed_seconds']<=plan['active_wall_seconds']
    cost_table=pd.DataFrame(record_costs)
    cost_table.to_csv(OUT/'complete_unit_costs.csv',index=False)
    process_table=pd.DataFrame(processes)
    process_table.to_csv(OUT/'physical_process_costs.csv',index=False)
    cold=pd.read_csv(OUT/'cold_repeat_costs.csv')
    assert len(cold)==9
    for task in TASKS:
        group=cold[cold.task==task].set_index('arm')
        for arm in ARMS:
            row=group.loc[arm]
            assert np.isclose(row.paired_cost_ratio_to_P_B,
                              row.cold_end_to_end_seconds/group.loc['P_B','cold_end_to_end_seconds'])
    summary=metrics.groupby(['task','arm'])[list(metric_names)].mean()
    summary.to_csv(OUT/'task_arm_means.csv')
    cost_summary=cost_table[cost_table.phase=='development'].groupby(['task','arm']).agg(
        unit_wall_median=('unit_wall_seconds','median'),unit_wall_total=('unit_wall_seconds','sum'),
        fit_wall_median=('fit_wall_seconds','median'),predict_wall_median=('predict_wall_seconds','median'),
        CPU_total=('CPU_seconds','sum'),fit_CUDA_total=('fit_CUDA_seconds','sum'),
        predict_CUDA_total=('predict_CUDA_seconds','sum'))
    cost_summary.to_csv(OUT/'task_arm_costs.csv')
    summary_rows=[]
    synthetic_rows=[]
    for arm in ARMS:
        accepted=read(OUT/'units/preflight/synthetic'/str(plan['synthetic_seed'])/arm/'acceptance.json')
        synthetic_rows.append(f'|{arm}|{accepted["batch_single_difference"]:.9g}|{accepted["modified_query_difference"]:.9g}|通过|')
    for task in TASKS:
        for arm in ARMS:
            row=summary.loc[(task,arm)]
            summary_rows.append('|'+task+'|'+arm+'|'+'|'.join(fmt(row[m]) for m in metric_names)+'|')
    paired_rows=[]
    for task in TASKS:
        row=principal.loc[(task,'spearman')]
        paired_rows.append(f'|{task}|{fmt(row["mean"],signed=True)}|[{fmt(row.low,signed=True)}, {fmt(row.high,signed=True)}]|{fmt(row["median"],signed=True)}|{int(row.wins)}/{int(row.ties)}/{int(row.losses)}|')
    mechanism=[]
    for task in TASKS:
        row=paired[(paired.task==task)&(paired.arm=='K_JENGA')&(paired.baseline=='K_SITE')&(paired.metric=='spearman')].iloc[0]
        mechanism.append(f'|{task}|{fmt(row["mean"],signed=True)}|[{fmt(row.low,signed=True)}, {fmt(row.high,signed=True)}]|')
    protections=[]
    for task in TASKS:
        recall=principal.loc[(task,'top10_recall'),'mean']
        regret=principal.loc[(task,'best10_regret'),'mean']
        protections.append(f'|{task}|{fmt(recall,signed=True)}|{fmt(regret,signed=True)}|')
    cold_rows=[]
    for task in TASKS:
        for arm in ARMS:
            row=cold[(cold.task==task)&(cold.arm==arm)].iloc[0]
            cold_rows.append(f'|{task}|{arm}|{fmt(row.cold_end_to_end_seconds,3)}|{fmt(row.paired_cost_ratio_to_P_B,3)}|{row.max_abs_prediction_difference:.3g}|')
    eligible=all(gates.values())
    status='COMPLETE_ELIGIBLE_FOR_SEPARATE_CONFIRMATION' if eligible else 'COMPLETE_NO_ELIGIBLE_CANDIDATE'
    conclusion=('Jenga通过本轮开发与保护门槛，具备申请独立确认预算的资格。它仍是开发候选，尚未成为替代P_B的发布模型。'
                if eligible else 'Jenga没有同时通过冻结的增益与保护门槛。本轮完整结题，继续保留P_B；不进入确认，也不改用其他核继续筛选。')
    old_pb=summary.loc[('OLD','P_B'),'spearman']
    old_jenga=summary.loc[('OLD','K_JENGA'),'spearman']
    gap=.60-old_jenga
    peak_gpu=max(p['peak_GPU_MiB'] for p in processes)/1024
    peak_rss=max(p['peak_RSS_bytes'] for p in processes)/2**30
    cpu_exact=sum(read(OUT/'worker_costs'/f'{p["stage"]}.json')['full_process_CPU_seconds'] for p in processes)
    gpu_event_fit=sum(cost_table.fit_CUDA_seconds)
    gpu_event_predict=sum(cost_table.predict_CUDA_seconds)
    failed_checks=[k for k,v in gates.items() if not v]
    gate_rows=[]
    gate_names={}
    def gate_row(key,label,value,threshold):
        gate_names[key]=label
        gate_rows.append(f'|{label}|{value}|{threshold}|{"通过" if gates[key] else "未通过"}|')
    gate_row('old_mean','OLD平均ΔSp',fmt(old['mean'],signed=True),'≥+0.010')
    gate_row('old_ci','OLD ΔSp区间下限',fmt(old.low,signed=True),'>0')
    gate_row('old_wins','OLD获益划分数',str(int(old.wins)),'≥18/30')
    for task in TASKS:
        if task!='OLD':
            gate_row(task+'_sp',task+' ΔSp区间下限',fmt(principal.loc[(task,'spearman'),'low'],signed=True),'≥−0.010')
        gate_row(task+'_recall',task+' 平均召回差',fmt(principal.loc[(task,'top10_recall'),'mean'],signed=True),'≥−0.010')
        gate_row(task+'_regret',task+' 平均regret增加',fmt(principal.loc[(task,'best10_regret'),'mean'],signed=True),'≤+0.5')
    audit=dict(status='PASS',main_predictions=270,cold_repeats=9,synthetic_queries=15,
        main_prediction_rows=samples,metrics_checked=279*5,paired_comparisons_checked=len(paired_checked),
        calls=calls,additional_fits=0,additional_predictions=0,R_truth_read=False,
        gate_checks=gates,physical_model_process_wall_seconds=physical_wall,
        local_saved_record_review_wall_seconds=time.perf_counter()-started,
        local_saved_record_review_CPU_seconds=time.process_time()-cpu)
    write(EV/'delivery_review.json',audit)
    cost_account=dict(physical_model_process_wall_seconds=physical_wall,
        completed_worker_CPU_seconds=cpu_exact,measured_failed_model_seconds=0.,
        synthetic_process_seconds=processes[0]['wall_seconds'],
        formal_and_repeat_fit_CUDA_event_seconds=gpu_event_fit,
        formal_and_repeat_predict_CUDA_event_seconds=gpu_event_predict,
        peak_GPU_process_GiB_sampled=peak_gpu,peak_tree_RSS_GiB_sampled=peak_rss,
        controller_saved_array_review_seconds=decision['development_review_seconds'],
        local_saved_record_review_seconds=audit['local_saved_record_review_wall_seconds'],
        recovery_seconds=receipt['recovery_seconds'],
        accounting='Process wall is the charged total; CUDA, CPU and nested phases are separate, not added to it.',
        unmeasured=dict(human_interaction_seconds=None,earlier_historical_research_total_seconds=None,
                        pre_freeze_preparation_elapsed_seconds=None,controller_auxiliary_CPU_seconds=None,
                        isolated_gpu_kernel_busy_seconds=None,gp_input_encoding_isolated_seconds=None),
        included_in_parent_wall=['process_startup','imports','data_and_asset_reading','input_encoding',
                                 'fit','predict','state_recording','output_saving'])
    write(OUT/'complete_cost_account.json',cost_account)
    scope=dict(status=status,numerical_complete=True,independent_recompute='PASS',
        archive_recovery='COMPLETE',main_outputs=270,repeat_outputs=9,
        candidate='K_JENGA',eligible_for_separate_confirmation=eligible,failed_checks=failed_checks,
        deployed=False,confirmation_run=False,R_truth_read=False,new_measurements=0,
        new_candidates_generated=0,model_calls=calls,gate_checks=gates)
    write(OUT/'delivery_scope_decision.json',scope)
    document=ROOT/'docs/汇报/Jenga核与K_SITE及P_B三臂比较完整报告_20261110.md'
    report=f'''# Jenga核、K_SITE与P_B三臂比较完整报告

任务：`{TAG}`。状态：**{status}**。

{conclusion}

三任务各30个配对划分、270份正式预测、9份完整冷复跑和15次合成查询均完成。OLD的P_B平均Spearman为{old_pb:.6f}，Jenga为{old_jenga:.6f}，同划分差为{old['mean']:+.6f}，95%配对区间[{old.low:+.6f}, {old.high:+.6f}]。该均值距0.60仍差{gap:.6f}；不同轮次的绝对均值不作为方法增量。

## 冻结范围

当前D0为2004条149nt序列，N为900条新增真实GBSA标签；合计2904条。只使用115—119及133—139的12个设计位点。R100真值和S379标签均未读取，数据活动指针保持原值。

OLD每折训练D0的1603条加全部N900，测试401条旧序列；NEW每折训练全部D0加N的720条，测试180条新增序列；A_GROUP测试N中的未见A片段，训练集合排除这些A片段，本轮每折训练2333–2722条、测试175–199条。三臂共用精确索引，分组实际行数保存在splits.json。种子为71110001—71110030、71210001—71210030、71310001—71310030；每任务首划分进行三臂冷复跑。模型随机状态统一20261030。

P_B固定TabPFN-3.5 Base、软件v9.0.0、原本地权重、C12显式类别、8视图、FP32、原生均值输出。两个核使用同一EpiK提交`{plan['epik_revision']}`，ACGU独热、FP64、训练内均值/总体标准差、Adam 0.05及200步末步。初始噪声方差0.1、信号方差1、jitter 1e-6；Jenga四碱基概率从均匀值0.25开始，与K_SITE匹配初始协方差。没有调参或外测试选步。

Jenga学习位点及碱基身份相关的统计相似性，K_SITE每个位点对不同碱基替换采用同一相关因子。核参数不是实验测得的能量或结构机制。

## 完整性能

Spearman和top10% recall越高越好；best10 regret、MAE、RMSE越低越好。真值和预测并列均按候选ID保持固定次序，Spearman使用平均秩。

|任务|流程|Spearman|top10% recall|best10 regret|MAE|RMSE|
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(summary_rows)}

唯一主要比较为K_JENGA−P_B。区间由完整配对划分bootstrap 20000次计算，胜平负针对Spearman。

|任务|平均ΔSp|95%配对区间|中位ΔSp|胜/平/负|
|---|---:|---|---:|---|
{chr(10).join(paired_rows)}

机制比较K_JENGA−K_SITE只回答增加碱基身份区分的作用，不替代与P_B的主要比较。

|任务|平均ΔSp|95%配对区间|
|---|---:|---|
{chr(10).join(mechanism)}

|任务|Jenga−P_B top10召回差|Jenga−P_B best10 regret差|
|---|---:|---:|
{chr(10).join(protections)}

逐划分五项指标和全部配对区间保存在[development_metrics.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/development_metrics.csv)和[development_paired.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/development_paired.csv)。距离及A/B覆盖分层见[development_strata.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/development_strata.csv)。细分层为描述性分析，不作模型切换或外测试调参依据。

## 门槛与下一步

OLD须同时达到平均ΔSp≥0.010、95%区间下界>0、至少18/30划分获益；NEW和A_GROUP的ΔSp区间下界≥−0.010；全部任务平均召回差≥−0.010，regret增加≤0.5原表单位。

|判定项|实测|冻结门槛|结果|
|---|---:|---:|---|
{chr(10).join(gate_rows)}

未通过项：{'、'.join(gate_names[k] for k in failed_checks) if failed_checks else '无'}。

{conclusion} 0.60仍是研究目标，本轮不能从一个开发均值或某个有利分层推导出已经达到该目标。任何后续方法变化都应另立冻结对照，不在本批外测试记录上选择家族门控、融合权重或额外训练步数。

## 完整成本与复跑

同一5090、同一环境、单GPU进程串行执行。计费模型进程墙钟合计{physical_wall:.3f}秒（{physical_wall/3600:.3f}小时），低于21600秒上限；任务控制器记录冻结起点至完成的主动墙钟{decision['active_elapsed_seconds']:.3f}秒。模型进程CPU累计{cpu_exact:.3f}秒。模型进程显存采样峰值{peak_gpu:.3f}GiB，模型进程树RSS采样峰值{peak_rss:.3f}GiB。采样峰值和Torch保留显存分别记录，不把它们解释成连续硬件峰值。

物理账包括合成预检、正式运行、冷复跑、启动、数据/权重读取、编码、拟合、预测和记录。无模型失败调用，失败模型成本实测为0。预检进程耗时{processes[0]['wall_seconds']:.3f}秒；远端正式/复跑保存记录复核{decision['development_review_seconds']:.3f}秒，另有本地交付复算与回收成本。内部fit/predict的CUDA事件累计分别为{gpu_event_fit:.3f}和{gpu_event_predict:.3f}秒；这些是内部区间，不能与完整进程墙钟再次相加，也不等于独立测得的GPU忙时。

冷计时从新进程启动到读取所需数据/资产、编码、拟合、预测和输出。每任务首划分各臂实测一次，复跑不新增科学种子。配对比在同任务同划分计算。

|任务|流程|完整冷墙钟/秒|相对P_B成本比|复跑预测最大绝对差|
|---|---|---:|---:|---:|
{chr(10).join(cold_rows)}

三任务冷成本比中位数：K_SITE为{cold[cold.arm=='K_SITE'].paired_cost_ratio_to_P_B.median():.3f}倍，Jenga为{cold[cold.arm=='K_JENGA'].paired_cost_ratio_to_P_B.median():.3f}倍。每任务只有一次完整冷测量，不把三次比值当作30次冷测量的分布。

实际调用与冻结上限完全一致：P_B为94次上下文、98次预测、784视图；两核共188次拟合、196次预测、37240个优化步。合计282次拟合/上下文和294次预测。训练梯度仅用于两核规定的参数，TabPFN权重未进行梯度更新。

完整总账：[physical_process_costs.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/physical_process_costs.csv)；逐流程内部明细：[complete_unit_costs.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/complete_unit_costs.csv)；各任务各臂成本：[task_arm_costs.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/task_arm_costs.csv)；冷复跑：[cold_repeat_costs.csv](D:/PyCharm_/FAD_clean/reports/{TAG}/cold_repeat_costs.csv)；成本口径及未测范围：[complete_cost_account.json](D:/PyCharm_/FAD_clean/reports/{TAG}/complete_cost_account.json)。各层级分别呈现，不重复相加。

## 独立复算与交付

CPU检查通过匹配初始化、官方Jenga公式及有限差分梯度、类别语义和全部划分。GPU合成预检覆盖401、535、668条、固定单条和合法改变后的668条查询；合法未知类别可使用内部NaN标记，最终输出全部有限。逐次训练状态、目标尺度、类别预处理、精度及权重记录通过隔离验收。

|流程|单条与对应批量输出绝对差|改变查询后的平均绝对差|训练状态隔离|
|---|---:|---:|---|
{chr(10).join(synthetic_rows)}

单条与批量差异按实际输出保存，不要求不同数值执行路径逐位相同；训练统计及来源的独立快照一致。改变后的查询与原查询使用相同训练状态，没有重新拟合类别字典或目标尺度。

独立复算直接读取保存数组：TabPFN由8视图及分布桶均值重构最终预测；两个核由保存位点矩阵、训练编码、系数及目标尺度重构均值。精确训练/测试索引、ID、真实标签、五项指标、训练统计、冷复跑、配对区间和成本账均一致。本地交付检查再次独立核对279份正式/复跑预测与45组配对指标，新增拟合和模型预测均为0。

完整回收{receipt['files']}个文件、{receipt['uncompressed_bytes']}字节，归档保存在[evidence/{TAG}/delivery.tar.gz](D:/PyCharm_/FAD_clean/evidence/{TAG}/delivery.tar.gz)。每份预测、必要拟合记录及原始日志见[reports/{TAG}/units](D:/PyCharm_/FAD_clean/reports/{TAG}/units)。

机器可读判定：[delivery_scope_decision.json](D:/PyCharm_/FAD_clean/reports/{TAG}/delivery_scope_decision.json)。交付复核：[delivery_review.json](D:/PyCharm_/FAD_clean/evidence/{TAG}/delivery_review.json)。冻结配置：[frozen_plan.json](D:/PyCharm_/FAD_clean/configs/experiments/{TAG}/frozen_plan.json)；精确划分：[splits.json](D:/PyCharm_/FAD_clean/configs/experiments/{TAG}/splits.json)。

## 解释范围

30次划分共享大量序列，配对区间衡量固定数据下的划分敏感性，不代表30批独立新实验；另保存按唯一序列或A片段聚类的描述区间。D0和N的标签来源不同，三类任务分别解释。没有新增盲测，未将R100用于训练、选择或验证。标签噪声上限、真实GBSA节省金额和历史全部研究总成本均未测定，不填0。此次结果不改变历史冻结结果，不自动部署模型。
'''
    assert not document.exists()
    document.write_text(report,encoding='utf-8')
    (OUT/'README.md').write_text(f'''# {TAG}

状态：**{status}**。270主预测、9完整冷复跑、15合成查询；保存数组独立复算PASS，完整回收COMPLETE。

[中文完整报告](D:/PyCharm_/FAD_clean/docs/汇报/Jenga核与K_SITE及P_B三臂比较完整报告_20261110.md)

- `development_metrics.csv`、`development_paired.csv`：完整科学结果及主要/机制比较。
- `development_strata.csv`、`development_cluster_intervals.json`：距离、片段覆盖和聚类描述。
- `units/`：逐预测、精确索引、核拟合状态、TabPFN视图/预处理记录。
- `cold_repeat_costs.csv`：9份完整冷复跑及预测一致性。
- `physical_process_costs.csv`、`complete_unit_costs.csv`、`task_arm_costs.csv`：物理账及流程成本。
- `development_calls.json`、`complete_cost_account.json`：累计调用、成本边界。
- `delivery_scope_decision.json`：门槛、范围和停止决定。

唯一候选K_JENGA晋级资格：{eligible}。100划分确认未运行；R100真值未读取；新增测量0。
''',encoding='utf-8')
    write(OUT/'delivery_complete.json',dict(scope,report=str(document),recovery_receipt=str(EV/'delivery_receipt.json'),
          delivery_unix=time.time(),local_finalization_wall_seconds=time.perf_counter()-started))
    print(json.dumps(dict(status=status,report=str(document),gates=gates,means=summary['spearman'].to_dict().__repr__()),ensure_ascii=False))


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    main()
