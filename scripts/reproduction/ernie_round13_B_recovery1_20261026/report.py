"""Render the completed or explicitly stopped B-only evidence package."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import REPORT,read,write,plan
def table(frame,cols):
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join('---' for _ in cols)+' |']
    for _,r in frame.iterrows():
        cells=[]
        for c in cols:
            v=r[c]
            if isinstance(v,(float,)):cells.append('—' if v!=v else f'{v:.6f}')
            else:cells.append(str(v))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)

def main():
    import pandas as pd
    destination=ROOT/'docs/汇报/第十三轮ERNIE结构特征条件收益实验报告_20261026_续跑1.md'
    if destination.exists():
        n=1
        while destination.with_stem(destination.stem+f'_B批次{n}').exists():n+=1
        destination=destination.with_stem(destination.stem+f'_B批次{n}')
    if (REPORT/'FAILED.json').exists() or not (REPORT/'BATCH_COMPLETE.json').exists():
        failure=read(REPORT/'FAILED.json') if (REPORT/'FAILED.json').exists() else {'status':'INCOMPLETE_NOT_ACCEPTED'}
        text='# 第十三轮ERNIE结构特征条件收益实验报告\n\n状态：STOPPED_NOT_ACCEPTED。B子集未完成验收，不作科学效果或确认资格判断。\n\n'+f"停止证据：[FAILED.json](../../reports/ernie_round13_B_recovery1_20261026/FAILED.json)。\n\n```text\n{failure.get('reason','未完成')}\n```\n\n已完成和失败尝试均保留于独立输出包；不重试、不扩大预算，不启动确认、MLI、算法或监控。第十二轮保持关闭。\n"
        destination.write_text(text,encoding='utf-8');print(str(destination));return
    d=read(REPORT/'stage_decision.json');audit=read(REPORT/'independent_audit.json');ledger=read(REPORT/'call_ledger.json');means=pd.read_csv(REPORT/'mean_metrics.csv');pairs=pd.read_csv(REPORT/'paired_comparisons.csv');cold=pd.read_csv(REPORT/'cold_costs_by_seed.csv');endpoint=pd.DataFrame(read(REPORT/'endpoint_timings.json')['rows']);complete=read(REPORT/'BATCH_COMPLETE.json')
    random=means[means.phase=='random'];motif=means[means.phase=='motif'];main=pairs[(pairs.baseline=='T')&(pairs.metric=='spearman')];mechanism=pairs[(pairs.phase=='random')&(pairs.baseline.isin(['M_B_RND','M_B_PRIOR']))&(pairs.metric=='spearman')]
    gates=pd.DataFrame([{'gate':k,'pass':v} for k,v in d['gates'].items()]);times=endpoint.groupby(['arm','n_query']).complete_e2e_seconds.agg(['min','median','max']).reset_index()
    recommendation='保留B作为具有完整开发证据的新表示流程；确认只报告资格，等待用户决定。' if d['overall_gates_pass'] else '保留固定TabICL＋P12主线；本次B流程没有通过全部既定门槛，不采用B替换主线，也不扩大结构表示搜索。'
    attribution='两项预定机制比较均有正向98.3333%校正证据。该证据支持本次固定配置相对匹配随机编码器和原始先验的预训练贡献。' if d['mechanism_adjusted_pretraining_attribution'] else '未同时获得相对匹配随机编码器和原始先验的正向98.3333%校正证据，不能将观察到的差异归因于预训练知识。'
    gate_rows=table(gates,['gate','pass'])
    distance=pd.read_csv(REPORT/'distance_strata.csv');eligible_distance=distance[(distance.status=='EVALUATED')&(distance.recipe_id.isin(['T','B']))]
    dist=eligible_distance.groupby(['phase','distance','recipe_id']).agg(evaluated_seeds=('seed','count'),mean_n=('n_test','mean'),spearman=('spearman','mean'),top10_recall=('top10_recall','mean'),best10_regret=('best10_regret','mean')).reset_index()
    text=f'''# 第十三轮ERNIE结构特征条件收益实验报告

状态：**{d['status']}**。本报告仅覆盖独立ERNIE路线B子集，全部480份开发预测及预定审计已完成；原A/B联合600份计划没有标为完成。

{recommendation}

随机B平均Spearman为 **{d['random_B_mean_spearman']:.6f}**；B−T平均配对增益 **{d['random_B_minus_T']['mean']:+.6f}**，97.5%区间 **[{d['random_B_minus_T']['ci_low']:.6f}, {d['random_B_minus_T']['ci_high']:.6f}]**，胜/平/负 **{d['random_B_minus_T']['wins']}/{d['random_B_minus_T']['ties']}/{d['random_B_minus_T']['losses']}**。有效收益与确认入口分别判定：整体门槛通过={d['overall_gates_pass']}，随机均值≥0.60={d['confirmation_mean_entry_met']}，确认资格={d['confirmation_eligible']}。本批未启动确认。

## 1. 冻结协议与证据完整性

当前数据为fad_latest_20261021，2004条149nt，独立gbsa、raw目标；12位点为115–119、133–139。随机141001–141030、片段分组143001–143030，所有流程共享精确训练/测试索引。固定官方ERNIE源码、通用checkpoint、FP32、完整输入、最后层第6头及66列对称softmax前分数，按[正式冻结方案](../项目记录/第十三轮ERNIE路线B正式开发冻结方案_20261026.md)执行。

T为P12，B为P12＋PT表示，M_B_RND/M_B_PRIOR为机制对照；TabICLv2版本、权重、八视图及训练内处理均未修改。参照保持XGB＋P12、CatBoost＋PE、RF＋PKE与原等权秩融合。所有真实训练处理只使用当前外层训练部分，没有额外特征或参数搜索。

独立审计 **{audit['status']}**：480份逐预测、240个TabICL训练状态、24个独立上下文重建、6个独立编码输入及180次保存树模型预测复核。共享索引、原始真值、候选ID、距离与八视图反变换均核对。完整配置、源码、环境、runner完成标记及预测位于[独立证据包](../../evidence/ernie_round13_B_recovery1_20261026/runs/)。机读审计见[independent_audit.json](../../reports/ernie_round13_B_recovery1_20261026/independent_audit.json)。

## 2. 排序、顶部发现与片段外推

随机30种子均值：

{table(random,['recipe_id','spearman','top10_recall','best10_regret','mae','rmse'])}

第一片段整组30种子均值：

{table(motif,['recipe_id','spearman','top10_recall','best10_regret','mae','rmse'])}

原融合是排序分数，其MAE/RMSE为空，不赋能量单位。top10%按测试集合数量向上取整；best10 regret为预测最低十条中的最低原始gbsa减测试集合最低gbsa。顶部排序按12位小数后canonical_index处理并列。

主要配对比较保留原两项族的97.5%口径，即使本批只实际运行B，也不放宽；20000次共同重采样，随机源2026102613。

{table(main,['phase','mean','ci_low','ci_high','wins','ties','losses'])}

完整三指标配对及固定参照的描述性比较见[paired_comparisons.csv](../../reports/ernie_round13_B_recovery1_20261026/paired_comparisons.csv)。不同种子不是独立外部数据集，跨种子的同一样本重复不按独立样本累计。

## 3. 机制证据

{attribution}

{table(mechanism,['baseline','mean','ci_low','ci_high','wins','ties','losses'])}

机制族仍按三项比较族保留98.3333%区间。机制证据只解释归因，不额外阻止整体流程获得确认资格；随机编码器和原始先验不转为候选。一个随机初始化只约束本次配置，不能概括全部随机表示。attention分数不是物理配对概率。

## 4. 训练距离分层

{table(dist,['phase','distance','recipe_id','evaluated_seeds','mean_n','spearman','top10_recall','best10_regret'])}

按12位点到当前训练集最近Hamming距离分为1、2、≥3。逐种子逐流程原始分层表见[distance_strata.csv](../../reports/ernie_round13_B_recovery1_20261026/distance_strata.csv)。不足20条标为INSUFFICIENT_ROWS，指标缺失不填0。原融合先在完整查询集形成，再取分层，不重新融合或挑选权重。分组测试与距离变化分别解释，不把高误差当作标签噪声或删除依据。

## 5. 完整成本与硬预算

实际尝试/完成账本一致：

```json
{json.dumps(ledger['completed'],ensure_ascii=False,indent=2)}
```

编码器阶段累计墙钟 **{ledger['encoder_wall_seconds']:.3f}秒/600秒**；B相关模型阶段 **{ledger['model_wall_seconds']:.3f}秒/3600秒**；批次运行至独立审计 **{complete['elapsed_seconds']/60:.2f}分钟/240分钟**。各阶段按单GPU进程顺序运行，CPU辅助≤2，显存/RSS检查分别以8/16GiB为上限。资产准备费用复用前一技术包单列，没有混入科学部署成本。

B完整全表PT提取每次逻辑冷部署计 **{d['costs']['full_table_B_extraction_per_cold_deployment_seconds']:.3f}秒**，没有除以60，也未摊入随机编码器费用。完整冷流程逐种子B/T比值的中位数 **{d['costs']['median_seedwise_ratio_B_over_T']:.3f}**，门槛50；每个种子的分子、分母见[cold_costs_by_seed.csv](../../reports/ernie_round13_B_recovery1_20261026/cold_costs_by_seed.csv)。

端到端从原始序列开始，经必要编码器进程退出后恢复已拟合TabICL状态；包含实际模型加载、运行时初始化、环境切换、通信、状态恢复、八视图预测及进程退出。计时没有额外fit。各行汇总三个固定计时种子：

{table(times,['arm','n_query','min','median','max'])}

B单条最大值 **{d['costs']['single_B_e2e_max_seconds']:.3f}秒**；401条最大值 **{d['costs']['query401_B_e2e_max_seconds']:.3f}秒**；两项门槛各60秒。驻留状态的纯预测时间与逐组件资源保留于各部署run的deployment.json，不替代完整端到端门槛。机制费用、树参照及保存模型复核分别记录。

## 6. 冻结判定与下一步

{gate_rows}

机读阶段决定见[stage_decision.json](../../reports/ernie_round13_B_recovery1_20261026/stage_decision.json)。{recommendation} {attribution}

若B未通过，本批负结果只约束这个固定单头66列流程。下一步优先讨论固定容量的P12排序目标适配：用匹配容量的回归头与pairwise排序头区分表示不足和学习目标不匹配，并继续以固定TabICL作为强对照；仅形成讨论建议，不追加本批方法、参数或预算。若B通过，则先审阅完整成本与归因，再决定是否使用其有效增益；未达0.60不能进入确认。

证据仍是同一张表的重复划分；未安排真实GBSA、MD或湿实验。第十二轮保持关闭。没有MLI、100种子确认、算法实验或监控；本批完成后停止。
'''
    destination.write_text(text,encoding='utf-8')
    write(REPORT/'report_delivery.json',{'report':str(destination.relative_to(ROOT)),'delivered_unix':time.time(),'batch_elapsed_seconds':time.time()-plan()['batch_start_unix'],'no_additional_training':True})
    print(str(destination))
if __name__=='__main__':main()
