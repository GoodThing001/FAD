# 当前数据与说明：FMN核糖开关

更新日期：2026-10-21。本目录为项目当前数据版本，原始数据与说明均由用户提供。

- [data.xlsx](data.xlsx)：最新原始数据表，2004条唯一149nt序列，原始四列为Docking Score、MMGBSA、Sequence、LEN。
- [FMN核糖开关突变信息.docx](FMN核糖开关突变信息.docx)：当前原始序列、突变位点及预测目标说明；按原样保留。
- [dataset.csv](dataset.csv)：实验标准表；MMGBSA映射为gbsa，Docking Score映射为dock，增加稳定candidate_id。正式入口由[active_dataset.json](../active_dataset.json)指定，SHA256登记于[registry.csv](../registry.csv)。
- [reference.json](reference.json)：由当前说明提取并与全表核对的原始参考序列、设计位点、目标及待确认事项。
- [source_document_manifest.json](source_document_manifest.json)：原始文件来源、项目内路径、SHA256及一致性检查。

## 当前数据定义

说明中的原始参考序列为149nt，与新表第1条序列完全一致。文档指定12个突变位点：**115、116、117、118、119、133、134、135、136、137、138、139**，从完整序列第1位起算。全部2004条序列在这12位之外均与该参考序列一致，实际变化位置也恰好是这12位。

直接预测对象为MMGBSA（结合自由能），标准表目标名为`gbsa`。Docking Score属于单独辅助测量，不能混入主线序列模型输入。目标或目标派生列不能作为特征。

文档写的理论突变数量为16,777,316。若按12位各自独立允许A/C/G/U、包含原始序列计算，应为`4^12 = 16,777,216`，与原文相差100。此处仅记录算术差异，不改写原件；候选全集仍须按真实设计限制定义。

说明没有提供NUPACK温度。现有30℃重算仍按暂定条件解释，不能因参考序列已明确而视为温度也已确认。

## 实验快照与历史版本

`source.xlsx`是本轮启动时保存的原始表快照，与`data.xlsx`逐字节相同；保留它用于核对已冻结运行的来源。`manifest.json`记录的是导入时状态，其中当时的“尚无参考序列”现由`reference.json`和原始说明补充；该冻结清单保留。

旧141nt数据、旧候选及其性能结论已退役，见[归档说明](../ARCHIVE_20261021.md)。旧坐标与旧WT不能用于本版本。当前运行中的配置、标准CSV及源码保持冻结；后续新增参考序列特征应使用独立配置和输出路径。

## 最终待测名单：采用v2（2026-11-01）

**当前采用的最终待测CSV为[pending_candidates_1000_predict_gain_v2_20261031.csv](pending_candidates_1000_predict_gain_v2_20261031.csv)**：1000条唯一新序列，其中900条用于未来训练，原R100保留外测身份。该文件与v2的`main/candidates_1000.csv`逐字节相同，真实gbsa、dock为空。

`dataset.csv`仍是已测2004条的唯一活动训练数据，不包含这1000条待测序列。`pending_candidates_1000_20261031.csv`是保留的v1备选记录；174家族约束对照标为`NOT_FOR_MEASUREMENT`，本次均不采用。

协议与标签接口见[使用说明](../../reports/one_shot_1000_v2_handoff_20261101/README.md)。当前为PENDING_PROTOCOL / PARKED，尚未提交测量。协议批准后使用专用绑定命令返回的`handoff_directory`作为有效交接版本；原始名单和模板保持冻结。返回标签应填写该版本的空白返回模板，不覆盖待测名单CSV。

## 2026-11-09：v2真实返回已整理

原待测名单作为冻结历史记录保留，用户已返回对应1000条计算结果。原2004条活动数据保持不变。新增900条非R、封存R100及来源归档见[返回批次](../measurement_returns/v2_20261109/README.md)；[2904条训练准备集](../prepared/fad_2904_v2_20261109/README.md)等待实验批准。现有协议绑定及PARKED标记尚未变更，新增模型调用为0。数据总入口见[数据集总览](../README.md)。

## 2026-11-09：额外facs补充

facs-gbsa工作簿384条记录中有4条表内重复副本和1条D0重合，去重后新增379条，与v2及R100均无交集。[3283条训练准备集](../prepared/fad_3283_v2_facs_20261109/README.md)已保存；原2904条对照集保留，活动入口仍为D0。当前待批准方案为三组固定模型比较，见[数据总览](../README.md)。
