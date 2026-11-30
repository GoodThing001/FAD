"""Publish the audited evaluation and consolidated workbook."""
import json
from pathlib import Path

import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/group5_final_20261129'


def markdown(frame):
    columns=list(frame.columns)
    lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join('—' if pd.isna(v) else f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    audit=json.loads((OUT/'independent_audit.json').read_text(encoding='utf-8'))
    assert audit['status']=='PASS'
    complete=json.loads((OUT/'execution_complete.json').read_text(encoding='utf-8'))
    frame=pd.read_csv(OUT/'audited_metrics_by_source.csv')
    contrast=pd.read_csv(OUT/'audited_paired_comparisons.csv')
    summary=pd.read_csv(OUT/'metric_summary.csv')
    diagnostics=pd.read_csv(OUT/'replay_design_diagnostics.csv')
    data=pd.read_csv(ROOT/'data/prepared/fad_5744_group5_20261129/dataset.csv')
    source=pd.read_csv(ROOT/'data/prepared/fad_5744_group5_20261129/sources.csv')
    headline=[]
    for task,arm,name in [('pooled_bridge','base_3383','历史池训练'),
                          ('pooled_bridge','plus_G5','历史池训练＋G5'),
                          ('all_sources','full_train','5744条全来源留出')]:
        rows=frame[(frame.task==task)&(frame.arm==arm)&(frame.scope=='all')&(frame.rule=='mean')]
        med=frame[(frame.task==task)&(frame.arm==arm)&(frame.scope=='all')&(frame.rule=='median')]
        headline.append(dict(评估=name,划分数=len(rows),测试条数=int(rows.test_rows.iloc[0]),
            Spearman=rows.spearman.mean(),Pearson=rows.pearson.mean(),Kendall=rows.kendall_tau.mean(),
            MAE=rows.MAE.mean(),RMSE=rows.RMSE.mean(),R2=rows.R2.mean(),
            顶部10召回=rows.top10_recall.mean(),均值前20命中率=rows.precision20.mean(),
            中位数前20命中率=med.precision20.mean(),best10_regret=rows.best10_regret.mean()))
    headline=pd.DataFrame(headline)
    source_result=[]
    for name,rows in frame[(frame.task=='all_sources')&(frame.rule=='mean')&(frame.scope!='all')].groupby('scope'):
        source_result.append(dict(来源=name,每折测试条数=int(rows.test_rows.iloc[0]),
                                 Spearman=rows.spearman.mean(),Pearson=rows.pearson.mean(),
                                 MAE=rows.MAE.mean(),RMSE=rows.RMSE.mean(),R2=rows.R2.mean()))
    source_result=pd.DataFrame(source_result)
    replay=frame[(frame.task=='old_same_budget')&(frame.scope=='all')&(frame.rule=='mean')].groupby('arm',sort=False)[['spearman','MAE','RMSE','top10_recall','precision20']].mean().reset_index()
    median_replay=frame[(frame.task=='old_same_budget')&(frame.scope=='all')&(frame.rule=='median')].groupby('arm',sort=False).precision20.mean()
    replay['median_precision20']=replay.arm.map(median_replay)
    diag=diagnostics.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    g5=contrast[(contrast.task=='pooled_bridge')&(contrast.metric=='spearman')].iloc[0]
    matched=contrast[(contrast.comparison=='matched_900-uniform_900')&(contrast.metric=='spearman')].iloc[0]
    pooled_median=frame[(frame.task=='pooled_bridge')&(frame.arm=='plus_G5')&(frame.scope=='all')&(frame.rule=='median')]
    pooled_d0=frame[(frame.task=='pooled_bridge')&(frame.arm=='plus_G5')&(frame.scope=='D0')&(frame.rule=='mean')]
    differences=(pooled_median.hits20-pooled_median.random_expected_hits20).to_numpy()
    rng=np.random.default_rng(20261129)
    interval=np.quantile(differences[rng.integers(0,len(differences),(20000,len(differences)))].mean(axis=1),[.025,.975])
    gates=dict(A1_precision20=float(pooled_median.precision20.mean()),A1_threshold=.475,
               A1_hits_above_random_interval=interval.tolist(),A2_D0_spearman=float(pooled_d0.spearman.mean()),A2_threshold=.51)
    gates['pass']=bool(gates['A1_precision20']>=.475 and interval[0]>0 and gates['A2_D0_spearman']>=.51)
    (OUT/'frozen_acceptance_100.json').write_text(json.dumps(gates,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    decision=('支持本有限池中优先考虑旧域匹配补充' if matched.low>0 else
              '支持本有限池中优先考虑随机补充' if matched.high<0 else
              '尚不能确认旧域匹配补充优于随机补充')
    report=f'''# 5744条数据整理与固定模型评估

交付日期为2026年11月30日，实验配置冻结于11月29日。数据ID为`fad_5744_group5_20261129`，计算协议为`FAD_D0_MMGBSA_COMPATIBLE_20261109`。

本次group5附件与11月23日归档表相同，2361条均已在既有记录中。汇总D0、N、S、R、G5得到5744条互不重复的真实标签，覆盖771种A片段、4876种B片段。全部149nt，变化限于115–119、133–139位。预测目标仅为`gbsa`。

## 数据来源

{markdown(source[['source','rows','A_families','B_families','gbsa_mean','gbsa_std']])}

主表位于`data/prepared/fad_5744_group5_20261129/dataset.csv`，各行保留来源及原记录路径。原始表与既有实验保持原路径。用户已确认数据来源及计算口径一致。R100沿用项目后续记录中的普通历史数据身份。

## 固定模型与主要指标

使用已冻结TabPFN-3.5原生回归，C12＋NUPACK M/J，8视图、FP32，模型seed为20261030。本轮不选择特征或调参。全局排序与回归误差使用原尺度预测均值，前20条名单另列冻结的预测中位数规则。

{markdown(headline)}

历史池对照的每折测试集相同，508条均来自旧3383条；基线训练2875条，新增臂训练5236条。加入G5的Spearman差值为 **{g5['mean']:+.6f}**，95%配对划分区间为 **[{g5.low:+.6f}, {g5.high:+.6f}]**，胜／平／负为{int(g5.wins)}/{int(g5.ties)}/{int(g5.losses)}。

全来源评估每折从5744条中按来源分层留出15%，训练4882条，测试862条，G5也参与测试。它与历史池测试的分布不同，两个绝对分数分别解释。

前20条命中率也依赖测试池的大小和来源构成。862条池与508条池之间的命中率变化不能直接解释为加入标签的收益；加入G5的收益使用历史池内的配对结果。

## 全来源留出的分来源成绩

{markdown(source_result)}

分来源Spearman先在每折该来源测试子集计算，再对100折取平均。它与跨来源混合计算的Spearman不具有加权平均关系。

沿用11月24日冻结的双指标门槛，历史池100划分中，中位数precision@20为{gates['A1_precision20']:.6f}，门槛0.475；相对随机期望命中数的95%区间为[{interval[0]:.4f}, {interval[1]:.4f}]；均值规则D0 Spearman为{gates['A2_D0_spearman']:.6f}，门槛0.51。该口径本轮判定为 **{'通过' if gates['pass'] else '未通过'}**。全局0.55未作为本轮晋级线。

## 原旧测试集的同预算回放

复用171001–171030种子与原D0拆分顺序，每折1603条D0训练、401条D0测试。补充池固定为N900＋S379＋R100＋G52361，共3740条。

`uniform_900`从该池均匀抽900条。`matched_900`同取900条，优先选择A片段在当前D0训练中出现的序列，再按距当前D0训练的最小12位点Hamming距离排序，随机打破并列。两种选择均不使用补充标签、测试标签或测试序列。`all_extra`另列全量补充，不作为同预算臂。

{markdown(replay)}

匹配减随机的Spearman差值为 **{matched['mean']:+.6f}**，95%配对划分区间为 **[{matched.low:+.6f}, {matched.high:+.6f}]**。本轮结果{decision}。

{markdown(diag)}

本有限池能提供的旧A片段补充不足900条。匹配臂平均只有19.72%来自当前D0训练见过的A，随机臂为4.52%；查询的平均最近距离分别为2.1294和2.1470。因此，这个回放比较的是预定的软匹配规则与均匀抽样，不能等同于900条充分匹配旧域的数据与900条广域数据的严格分布对照，也不能据此排除更充分的定向补充价值。

此处固定模型为当前TabPFN/MJ，原0.515081对应TabICL/P12。原测试序列相同，但模型不同，因此以表中D0_only为本轮对照，不能把本轮分数直接减0.515081称为数据收益。

## 模型交付与证据

共完成421次拟合、420次测试预测；最后一次为全部5744条的部署拟合。模型阶段墙钟为{complete['wall_seconds']/60:.2f}分钟。完整模型及上下文保存在服务器本实验目录的`final_model/`，配方、训练上下文和特征也随交付保存。全量拟合模型的性能以留出结果说明，没有另报训练内准确率。

`shared_splits.json`保存全部实际索引，`cells/`保存逐条真值、预测均值、中位数及训练／测试索引。`audited_metrics_by_source.csv`为逐折分来源指标，`metric_summary.csv`含所有指标区间，`audited_paired_comparisons.csv`为配对差值与方向一致的胜平负。

从保存预测独立复算{audit['cells']}个单元、{audit['metric_rows']}组指标，最大数值差{audit['maximum_metric_difference']:.3g}，训练测试隔离、原旧测试索引和900条预算均通过。复算新增模型调用0。

## 解释范围

100种子确认反映固定历史数据表上的划分稳定性。全来源随机留出包含相同A片段背景，不能代表完全未见A的泛化能力，也不是新独立盲测。旧域匹配回放为30划分开发证据，下一批真实选样收益仍需后续验证。

全部区间是条件于现有数据的划分bootstrap。多个次要指标供描述，不以逐项区间筛选新配方。命中定义为真实gbsa前10%的池内成员，不能解释为湿实验成功率。小于20条的分来源测试池采用min(20,n)名单，只在全测试池报告主要precision@20。

近邻标签差异不能单独证明测量噪声上限，历史曲线外推也不能证明0.55不可能达到。本轮只报告已经完成的固定配方结果。NUPACK温度沿用暂定30℃。
'''
    (OUT/'最终结果报告.md').write_text(report,encoding='utf-8')
    document=ROOT/'docs/汇报/5744条数据整理与固定模型最终评估_20261130.md'
    document.parent.mkdir(parents=True,exist_ok=True)
    document.write_text(report,encoding='utf-8')
    headline.to_csv(OUT/'headline_metrics.csv',index=False,encoding='utf-8-sig')
    source_result.to_csv(OUT/'source_headline_metrics.csv',index=False,encoding='utf-8-sig')
    workbook=Workbook()
    workbook.remove(workbook.active)
    for name,df in [('主指标',headline),('分来源',source_result),('同预算回放',replay),('回放样本构成',diag),
                    ('配对差值',contrast),('指标区间',summary),('数据来源',source),('全部5744条',data)]:
        ws=workbook.create_sheet(name)
        ws.append(list(df.columns))
        for row in df.itertuples(index=False,name=None):
            ws.append([None if pd.isna(v) else v for v in row])
        ws.freeze_panes='A2'
        ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.font=Font(name='Arial',bold=True,color='FFFFFF')
            cell.fill=PatternFill('solid',fgColor='264653')
        for col in ws.columns:
            letter=col[0].column_letter
            ws.column_dimensions[letter].width=65 if col[0].value=='Sequence' else min(40,max(14,len(str(col[0].value))+3))
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font=Font(name='Arial',size=10)
                if isinstance(cell.value,float):cell.number_format='0.0000'
    workbook.save(OUT/'数据总表与最终指标_5744条.xlsx')
    state_path=ROOT/'data/current_research_state.json'
    state=json.loads(state_path.read_text(encoding='utf-8-sig'))
    state['latest_evaluation_20261129'].update(status='COMPLETE_AUDITED',report=str(document.relative_to(ROOT)),
        model_fits=421,predictions=420,headline_metrics=headline.to_dict('records'),
        replay_matched_minus_random=float(matched['mean']))
    state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(headline.to_string(index=False))
    print('report:',document)


if __name__=='__main__':
    main()
