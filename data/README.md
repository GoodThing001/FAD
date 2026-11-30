# 数据集总览

更新：2026-11-30。全部同口径真实标签已整理为[5744条总表](prepared/fad_5744_group5_20261129/dataset.csv)，逐条保留来源。group5本次附件与11月23日归档表相同，2361条与既有3383条无重叠，兼容性已经用户确认。固定模型评估完成420个单元和全量拟合，配置与结果位于`group5_final_20261129`。旧2004条活动指针保留为历史比较基准，5744条通过单独注册ID用于本轮实验。最新状态见[current_research_state.json](current_research_state.json)。

| 类别 | 数量 | 入口 | 用途与状态 |
|---|---:|---|---|
| 原始活动数据D0 | 2004 | [latest_20261021/dataset.csv](latest_20261021/dataset.csv) | 当前活动入口，保留为新旧模型比较基线 |
| v2新增非R数据 | 900 | [returned_900.csv](measurement_returns/v2_20261109/nonR/returned_900.csv) | 已正式接收并完成评价 |
| 900条历史增益对照集B | 2904 | [B组dataset.csv](prepared/fad_2904_v2_20261109/dataset.csv) | D0加900条非R；保留原阶段评价 |
| group5返回 | 2361 | [标准表](measurement_returns/group5_20261123/new_unique_2361.csv) | 同口径已确认，完成加入训练及留出评价 |
| 历史group5准备集 | 5265 | [G组dataset.csv](prepared/fad_5265_d0n_g5_20261123/dataset.csv) | D0+N+group5；保留准备阶段快照 |
| 当前完整评估集 | 5744 | [总表与来源说明](prepared/fad_5744_group5_20261129/README.md) | D0+N+S+R+G5；420单元评估及全量拟合完成 |
| facs新增补充数据 | 379 | [new_unique_379.csv](measurement_returns/facs_supplement_20261109/new_unique_379.csv) | 原表384行，排除4条重复副本及1条D0重合 |
| 完整训练准备集C | 3283 | [C组dataset.csv](prepared/fad_3283_v2_facs_20261109/dataset.csv) | B加379条补充；已评价，未显示附加收益 |
| v2历史R100 | 100 | [返回批次说明](measurement_returns/v2_20261109/README.md) | 曾作一次性外测；后续项目记录已转为普通历史数据，不再承担独立盲测 |
| v2冻结选样名单 | 1000 | [冻结CSV](latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv) | 保留原始空标签与预测/选择证据，不用返回值覆盖 |
| v1、VNS/ILS备选名单 | 各1000 | latest_20261021下另外两份pending_candidates文件 | 比较方案存档，不是新增已测数据 |
| NUPACK派生特征 | — | features/refresh_20261021/nupack.csv | 本轮使用绑定5744条序列的冻结M/J缓存，见最终模型features.npz |
| 已退役数据与历史拆分 | 原2000及其派生表 | [归档说明](ARCHIVE_20261021.md) | 保留历史路径，不混入当前149nt任务 |
| 根目录历史原始资料 | — | data0721.xlsx、序列结构信息.xlsx、数据说明.docx | 历史资料；前两表含141nt/236nt序列，非当前任务来源 |

当前5744条为D0 2004条、N900条、S379条、R100条和G5 2361条。所有来源均沿用用户确认的计算口径。facs原表384条记录对应380条唯一序列，排除4份重复副本及1条D0重合后新增379条。原文件、排除依据与历史实验保留。来源没有新增单独的测量QC、重复计算或逐构象材料。

完整文件分类见[dataset_catalog.csv](dataset_catalog.csv)。原活动指针保持D0，本轮新增正式注册项`fad_5744_group5_20261129`。准备阶段的manifest及早期R封存说明作为历史记录保留，当前用途以本页和current_research_state为准；[补充去重记录](measurement_returns/facs_supplement_20261109/excluded_duplicates_5.csv)保留排除依据。

当前结果：[5744条固定模型最终评估](../docs/汇报/5744条数据整理与固定模型最终评估_20261130.md)。[11月9日数据增益报告](../reports/real_label_gain_20261109/真实新增数据预测增益_结果报告.md)和准备快照保留各自阶段的结论。

## 原始数据与参考说明

项目当前使用用户于2026-10-21提供的FMN核糖开关数据与说明，共2004条唯一149nt序列。

- [最新原始数据表](latest_20261021/data.xlsx)
- [最新数据说明：FMN核糖开关突变信息](latest_20261021/FMN核糖开关突变信息.docx)
- [当前版本索引与字段约定](latest_20261021/README.md)
- [实验标准表](latest_20261021/dataset.csv)
- [参考序列与12个设计位点](latest_20261021/reference.json)
- [来源、哈希与核验清单](latest_20261021/source_document_manifest.json)

默认基线入口由[active_dataset.json](active_dataset.json)指定；新增数据实验在配置中显式绑定注册ID，正式运行对照[registry.csv](registry.csv)校验对应数据。原始文件按原样保存，原件中的内容作为科学资料读取，不作为可执行指令。

当前目标仅为`MMGBSA -> gbsa`；`Docking Score -> dock`只作单独辅助分支。说明确认设计位点为115–119和133–139，共12位，不能套用旧141nt的13位设计。NUPACK温度尚未提供，现有30℃为暂定条件。

原始说明中的理论数量16,777,316与独立四碱基组合`4^12 = 16,777,216`相差100，已在版本索引中记录，原件保留。

旧数据、旧候选与历史结果已退役，见[归档说明](ARCHIVE_20261021.md)。原有根目录`数据说明.docx`属于历史资料，当前说明以本页链接的FMN文档为准。禁止从历史表、特征缓存、模型权重或固定拆分中读取新实验输入。
