"""Package existing-column snapshot evidence without starting further work."""
from pathlib import Path
import csv
import json
import shutil
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/rna_round16_columns_snapshot_20261027_185007_review1'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    scope=read(OUT/'scope_decision.json');audit=read(OUT/'independent_saved_array_review.json')
    assert audit['status']=='PASS_FOR_CAPTURED_OUTPUTS_ONLY'
    recovery=ROOT/scope['source_recovery'];saved=recovery/'saved';tag='rna_round16_columns_3080_20261027'
    plan=read(saved/'configs/experiments'/tag/'background_frozen.json')
    source=ROOT/'reports/rna_feature_adaptation_round16_20261027/feature_catalog.csv'
    shutil.copyfile(source,OUT/'existing_full_feature_catalog.csv')
    catalog=pd.read_csv(OUT/'existing_canonical_and_alias_catalog.csv',keep_default_na=False)
    entries={}
    for row in catalog.to_dict('records'):entries.setdefault(row['feature_id'],row)
    identity=[]
    for j,name in enumerate(plan['source_features']):identity.append({'unit':f'ADD_{j:04d}','kind':'add','feature':name,**entries[name]})
    positions=[115,116,117,118,119,133,134,135,136,137,138,139]
    for j in range(48):
        identity.append({'unit':f'DROP_P_{j:02d}','kind':'drop','feature':str(j),'feature_id':f'P12_column_{j:02d}',
            'canonical_id':f'P12_column_{j:02d}','group_id':'P12','coordinates':str(positions[j//4]),
            'chinese_name':f'P12第{j}列删除；位点{positions[j//4]}的ACGU编码第{j%4}列',
            'formula':'remove one existing P12 one-hot column; other columns unchanged','alias_of':'',
            'status':'FROZEN_COLUMN_DELETION'})
    pd.DataFrame(identity).to_csv(OUT/'unit_to_column_identity.csv',index=False)
    seed=pd.read_csv(OUT/'seed_scope.csv');cost=read(OUT/'calls_resources_observed.json')
    obs=read(saved/'snapshot_observation.json')
    complete=seed[seed.saved_complete_marker].seed.tolist()
    partial=seed[(seed.captured_accepted>0)&(~seed.saved_complete_marker)]
    count=sum(1 for _ in csv.DictReader((OUT/'all_299700_planned_units.csv').open(encoding='utf-8-sig',newline='')))
    assert count==299700 and int(seed.captured_accepted.sum())==scope['captured_accepted_outputs']
    assert len(pd.read_csv(OUT/'column_coverage_and_interval_availability.csv'))==9988
    findings={'status':'PASS_SNAPSHOT_DELIVERY_SCOPE','all_planned_csv_rows':count,'accepted_outputs':scope['captured_accepted_outputs'],
        'saved_array_review':audit['status'],'all_4994_column_identities':len(identity),'full_30_plus_30_inference_available':False,
        'new_contexts':0,'new_predictions':0,'new_feature_extractions':0,'remote_state_changed':False,
        'research_B_started':False,'existing_summary_rewritten':False,'monitor_settings_changed':False}
    write(OUT/'delivery_review.json',findings)
    report=ROOT/'docs/汇报/新数据集完整汇总_20261027/补充_3080逐列批只读回收快照_20261027_1850.md'
    assert not report.exists()
    prefix='../../../reports/'+OUT.name+'/'
    evidence='../../../'+scope['source_recovery'].replace('\\','/')+'/'
    ledger=cost['sum_at_observation'];resources=cost['resources']
    rows='\n'.join(f"| {int(r.seed)} | {int(r.captured_accepted)} / 4995 | {int(r.captured_attempted_not_accepted)} | {r.scope_state} |" for r in seed.itertuples() if r.captured_accepted>0)
    text=f'''# 第十六轮3080逐列证据回收快照

状态：**RUNNING_PARTIAL_SNAPSHOT**。只读观测时间为北京时间{scope['snapshot_started_BJT']}；各SQLite的一致快照分别建立于回收窗口内，窗口结束于{scope['snapshot_finished_BJT']}。

已取得**{scope['captured_accepted_outputs']:,} / 299,700**份已接受输出，6个随机种子完整、另2个随机种子部分完成。尚缺{scope['missing_accepted_outputs']:,}份已接受输出；30个分组种子尚无输出。未发现正式后台批失败标记，两个实际模型进程仍在运行。这是已授权任务的证据快照，不能作为逐列批结题。

## 三种范围分别记录

| 范围 | 当前证据状态 | 可用结论 |
|---|---|---|
| 5090精简主批 | 已完成开发与预定复跑；成本补正后结题 | TF和A0未获得有效开发收益；TF冷费用下界已失败 |
| 3080逐列子集 | RUNNING_PARTIAL_SNAPSHOT | 6个完整随机种子及2个部分随机种子的保存输出可追溯 |
| 原始第十六轮全矩阵 | NOT_COMPLETE | 完整背景组删除及AF仍未完成 |

5090当前成本依据为[成本补正结题报告](../第十六轮RNA特征与TabICL适配_成本补正结题报告_20261027.md)：TF成本比中位数至少91.826382倍，完整比值仍未确定；旧24.18倍不作为成本达标证据。第十六轮已实际完成原生A0和组级选择TF，不将相同配置再列成未做实验。

## 回收范围与时间边界

原任务位于RTX3080Ti服务器的`C:\\Users\\zh\\project\\FMN_R16_COLUMNS_20261027`，正式run为`rna_round16_columns_3080_20261027_background_recording1`。唯一数据为fad_latest_20261021，2004条149nt，目标为独立gbsa。固定目录含4946个规范数值列追加、48个P12独热列删除及每种子同机T0，每外层4995输出，30随机171001–171030和30第一片段分组173001–173030。

回收使用现有SSH连接；SQLite以`mode=ro`打开并备份到内存，传回一致的SQL快照，再在新的本地目录恢复。远端没有新增或改写文件。活跃日志和进度各有自己的读取时间；它们与稍后建立的SQLite快照不强制对齐为同一个全局瞬间。[原始观测及时间](../../../{scope['source_recovery'].replace(chr(92),'/')}/saved/snapshot_observation.json)、[回收凭据](../../../{scope['source_recovery'].replace(chr(92),'/')}/recovery_receipt.json)。

| 种子 | 已接受输出 | 尚在尝试、未接受 | 范围状态 |
|---|---:|---:|---|
{rows}

其余52个种子在快照中没有输出。两个ATTEMPTED单元不计作完成，也不计作失败；后续远端进度不会自动写入此冻结快照。[60种子范围表]({prefix}seed_scope.csv)。

## 表格与保存数组复核

- [全299700个预定单位CSV]({prefix}all_299700_planned_units.csv)：每个预定种子和列均占一行；尚无结果、进行中和已接受输出分别标记。缺失指标、增量和区间保持空白，不以0填补。
- [已取得逐种子逐列结果]({prefix}captured_columns_per_seed.csv)：保留全部已保存正负方向及不可辨识项，只在同3080、同种子T0上计算配对差。
- [4994个列操作的身份与定义]({prefix}unit_to_column_identity.csv)、[既有完整规范与别名目录]({prefix}existing_full_feature_catalog.csv)：列顺序来自回收的冻结配置与缓存；定义目录来自本地既有第十六轮记录，来源另列，不冒充新提取结果。
- [列覆盖与区间可用性]({prefix}column_coverage_and_interval_availability.csv)：随机与分组分别列出。没有任何一列取得30随机和30分组的完整证据，本快照不计算少种子置信区间或同时区间，不作最佳列判定。
- [同机T0]({prefix}same_3080_T0.csv)、[既有种子审计]({prefix}existing_seed_audits.json)及[本地独立复核]({prefix}independent_saved_array_review.json)。

本地复核读取{scope['captured_accepted_outputs']:,}份保存预测，核对候选ID、原始测试真值、八视图均值和五项指标，全部一致；60份预定外层索引与5090既有精确划分逐项一致。6个完整种子的原保存数组审计均通过；本次复核状态为PASS_FOR_CAPTURED_OUTPUTS_ONLY，不表示完整逐列批通过。训练内常数导致的相同输入复用保持不可辨识，配对效应为空；不将继承的相同预测解释为经过独立估计的零效应。

## 调用、资源和成本

进度文件读取时，两worker累计上下文尝试{ledger['contexts_attempted']:,}次、预测尝试{ledger['predicts_attempted']:,}次、已计逻辑视图{ledger['views_charged']:,}，均低于299700/299700/2397600上限。既有技术4上下文、4预测、32视图单列保留，不重做。调用账与稍后取得的SQLite单位数采用各自时间，不相减制造异常。

累计完整进程树主机RSS峰值{resources['peak_combined_RSS_GiB']:.6f}GiB，设备观察显存峰值{resources['peak_device_used_GiB']:.6f}GiB，低于20GiB/11GiB上限。Windows WDDM逐进程NVML及历史技术完整主机峰值仍为缺失。各单元Torch峰值和CPU/CUDA计时保留在[已取得暖缓存成本表]({prefix}captured_warm_cost_per_seed.csv)，[调用、资源及实际进程]({prefix}calls_resources_observed.json)单列累计口径。

这些单元费用是在既有共享特征缓存和模型资产条件下的实测计算成本，未包含完整冷提取及资产准备，不能当作冷部署费用。继承单位原计时为空，不补0；并行进程时间不直接相加为批次墙钟。截止时间及调用额度未改变。

## 可并入完整汇总的材料

可以并入：本次带北京时间的范围快照、6个完整种子的已审计身份、全目录和别名映射、8个种子的同机T0与已保存单元、暖缓存成本和资源记录，以及仍缺266,441份输出的范围说明。应以[机器可读范围决定]({prefix}scope_decision.json)更新未完成事项的时间点，而不替换全轮状态。

暂不能并入：完整逐列正负结论、30种子配对区间、4994项同时区间、最佳列或确认资格。完整背景组删除和AF仍为未完成；既有技术写表失败包保留，不能与当前正式后台任务的运行状态混为一谈。

本次新增模型加载、上下文、拟合、预测、特征提取均为0；没有重启、续跑、重提、扩大预算或创建监控，也未改写原完整汇总。指令B的固定TabICL学习曲线仍是独立待执行建议，本次未生成运行任务或启动实验。

## 适用范围

列效应以同硬件同划分配对为限；已有同表重复划分不是独立外部验证。此快照只代表所列读取窗口，不代表之后的运行状态。未完成和不可辨识均保留，缺失不作零结果。
'''
    report.write_text(text,encoding='utf-8')
    (OUT/'README.md').write_text('# 3080逐列批只读快照\n\n状态：RUNNING_PARTIAL_SNAPSHOT。\n\n[补充说明](../../docs/汇报/新数据集完整汇总_20261027/'+report.name+')；[范围决定](scope_decision.json)；[全预定范围CSV](all_299700_planned_units.csv)；[已取得结果](captured_columns_per_seed.csv)；[保存数组独立复核](independent_saved_array_review.json)。\n\n缺失结果与区间为空，不能把全范围表的行数当成已完成输出数。\n',encoding='utf-8')
    write(OUT/'report_artifact.json',{'path':str(report.relative_to(ROOT)),'status':scope['status'],'original_summary_modified':False,'new_model_calls':0})
    print(json.dumps({'report':str(report.relative_to(ROOT)),'delivery':findings},ensure_ascii=True))


if __name__=='__main__':main()
