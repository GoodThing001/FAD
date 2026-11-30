# 固定标签Spearman优化交接：截至Jenga三臂结题

日期：2026-11-10。工作目录：`D:\PyCharm_\FAD_clean`。

**当前保留P_B作为固定标签条件下的科研回归候选。最近的Jenga、K_SITE、P_B三臂实验已完整结题，独立复算和原包回收全部完成，Jenga未获晋级资格。当前没有需要继续执行的Jenga阶段。**

用户暂时不能补充标签，希望只利用现有标签优化方法，向OLD Spearman 0.60推进。当前成果没有达到0.60。本交接用于新对话接任、理解现状和讨论下一项工作；已完成任务的执行命令和剩余时间不构成启动新实验的授权。

## 1. 接任时先读什么

按下列顺序阅读，不必重跑已经通过的科学审计。

| 顺序 | 材料 | 作用 |
|---|---|---|
| 1 | [项目AGENTS.md](D:/PyCharm_/FAD_clean/AGENTS.md) | 数据身份、泄漏限制、运行及记录约定；其中2026-10-21之前的数据与成绩为历史背景 |
| 2 | [Jenga三臂完整报告](D:/PyCharm_/FAD_clean/docs/汇报/Jenga核与K_SITE及P_B三臂比较完整报告_20261110.md) | 最新完成结果、统计决定、完整冷成本和复核范围 |
| 3 | [Jenga交付状态](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/delivery_complete.json) | 确认数值完整、科学未晋级、回收完整三种状态 |
| 4 | [K_SITE与P_B排序分层诊断](D:/PyCharm_/FAD_clean/docs/汇报/K_SITE与P_B排序分层诊断及下一步方案_20261110.md) | 上一批七臂保存预测的距离、A/B覆盖和反复错序分析 |
| 5 | [原P_B开发与100划分确认报告](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/结果报告.md) | P_B成为科研候选的依据，以及新增900条的收益分解 |
| 6 | [原100划分OLD错序诊断](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/old_rank_error_diagnostic/OLD排序错误分层诊断报告.md) | 900条与P_B具体改善了什么，哪些错误仍然存在 |

第4项文档中的“Jenga备选尚未执行”属于它形成时的状态，现已由第2项完成报告取代。里面的64条局部标签试点仍只是建议，未生成候选、未提交测量，用户当前也没有补标签条件。

## 2. 当前目标、授权与工作方式

研究目标是提高现有标签条件下的序列到GBSA排序能力，重点关注OLD，同时保护NEW和A_GROUP。用户希望方案有明确假设、成套对照、精确预算和可停止的结论，不接受只写方案而不执行已授权任务，也不希望每个已授权阶段重复确认。

当前交接动作仅涉及本地材料整理。接任后先读取已有记录并汇报理解；有明确的新任务授权时，再按其冻结范围连续执行。Jenga本轮已结束，不需要重新预检、补跑、扩展核、替换第二名或启动100划分确认。

持续有效的边界：

- 只用当前149nt体系；保留原包、源码、配置、划分、失败账和历史决定。
- 不使用R100训练、调参、选择方法或反复评测新方案。R100曾在此前冻结任务中揭示，不能重新称为未知盲测。
- 暂不新增标签、真实GBSA、MD、湿实验、新序列搜索或测量提交。
- 不自动改活动数据指针，不部署或替换业务模型，不创建定时监控。
- CPU保存记录复算与新模型调用分开。已经PASS的复核不为交接再跑一次。
- 缺失成本保留null；实际物理账、独立方法成本、历史累计成本分别陈述。父级墙钟与内部阶段不能相加。
- 新任务需新标识与新输出目录；不把历史预算或旧合同当作新执行许可。任何预检、失败和重试都计入对应已授权上限。

## 3. 数据、片段与模型身份

### 数据

| 名称 | 当前含义 | 本地入口与用途 |
|---|---|---|
| 活动身份 | `fad_latest_20261021` | [active_dataset.json](D:/PyCharm_/FAD_clean/data/active_dataset.json)、[registry.csv](D:/PyCharm_/FAD_clean/data/registry.csv)；活动指针仍指向D0 |
| D0 / OLD原数据 | 2004条唯一149nt序列，独立`gbsa`标签 | [dataset.csv](D:/PyCharm_/FAD_clean/data/latest_20261021/dataset.csv) |
| N / 新增900条 | v2非R部分的900条真实返回标签 | [N.csv](D:/PyCharm_/FAD_clean/data/experiments/real_label_gain_20261109/N.csv)；最近方法实验使用D0+N共2904条 |
| R100 | 已隔离的100条外测序列 | 最新任务只读取[R_identities.csv](D:/PyCharm_/FAD_clean/data/experiments/real_label_gain_20261109/R_identities.csv)作身份排除，不读取真值 |
| S379 | 独立来源的379条补充标签 | 原Spearman任务比较过直接加入和SUP，未获晋级；继续保留，最近关系、核及RNA适配任务不使用S |
| 参考与坐标 | 当前149nt骨架；A=115–119共5nt，B=133–139共7nt | [reference.json](D:/PyCharm_/FAD_clean/data/latest_20261021/reference.json) |

目标是原尺度`gbsa`最小化，排序时数值越小越好。`dock`、标签派生量、全数据目标统计不能作为主线输入。全部编码、类别字典、目标尺度与选参只在当前训练折建立。旧141nt体系、旧位点和旧权重身份不能套用。

P12和C12均包含完整12个设计位点身份：P12为48列ACGU独热，C12为12列显式类别。二者的信息区别不能简单写成“C12包含而P12丢失碱基身份”。

### 模型角色

| 记号 | 定义 | 当前角色 |
|---|---|---|
| T_OLD | 固定TabICLv2＋P12，只用当折D0训练 | 数据收益对照 |
| T_B | 相同TabICLv2＋P12，用当折D0＋N训练 | 同数据方法对照 |
| P_B | TabPFN-3.5 Base＋C12，D0＋N，原生回归均值 | 已通过固定数据内部增量确认的科研候选；最近几轮仍保留 |
| K_SITE | EpiK位点独立序列核精确GP | 位点异质性对照，未超过P_B |
| K_JENGA | EpiK碱基身份相关Jenga核精确GP | 最新唯一升级候选，未通过，已停止 |

P_B固定软件v9.0.0、提交`c70b6ef0488858d32244c52222abfc0c5be207d6`，模型仓库`Prior-Labs/tabpfn_3_5`、版本`06bf2ba35c80a92a3b9abb436b99cf49e7a0365e`，权重`tabpfn-v3.5-20260909.safetensors`。使用原生V3_5接口、本地权重、8视图、FP32、`fit_preprocessors`、`tuning_config=None`、模型seed=20261030、原尺度均值输出；全部12列显式类别。以现有冻结文件和实际展开配置为准，不自动升级版本。

已交付的全量P_B配方在[final_candidate/README.md](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/final_candidate/README.md)、[recipe.json](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/final_candidate/recipe.json)及[training_ids.csv](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/final_candidate/training_ids.csv)。训练顺序为D0原顺序2004条，再追加按candidate_id排序的N900。该README里的fit/predict示例会产生新调用，阅读交接时不要执行。

P_B作为回归科研候选，不等于已经替换历史TabICL动态贪心T。回归精度、有限池发现效率和新序列真实测量效果是三个不同结论。

## 4. 已完成研究链及结论

| 任务 | 完成范围与结果 | 入口 |
|---|---|---|
| `real_label_gain_20261109` | 新域30划分和此前冻结R100比较；D0+N优于仅D0的方向明确，S379没有额外收益；R100正式校正区间仍跨0 | [结果报告](D:/PyCharm_/FAD_clean/reports/real_label_gain_20261109/真实新增数据预测增益_结果报告.md) |
| `spearman_gain_20261109_r1` | 原30桥接、三任务开发、唯一P_B三任务各100划分确认及最终配方完成；`PASS_INTERNAL_GAIN_CONFIRMATION` | [结果报告](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/结果报告.md) |
| 原OLD保存预测诊断 | 100个OLD确认划分、300份预测，新增模型调用0；区分900条数据收益与P_B方法收益 | [诊断报告](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/old_rank_error_diagnostic/OLD排序错误分层诊断报告.md) |
| `spearman_relations_20261109_r1` | 540份外层预测；B关系岭、A×B关系岭、成对排序、训练内折外残差修正均未超过P_B；完整负结果 | [中文报告](D:/PyCharm_/FAD_clean/docs/汇报/固定标签关系表示与排序优化比较报告_20261109.md) |
| `spearman_pb_localrank_20261109_r1` | 270份正式预测；相邻B二碱基追加无收益，训练内秩目标OLD仅+0.002973，未达+0.005门槛；保留P_B | [中文报告](D:/PyCharm_/FAD_clean/docs/汇报/P_B紧凑B片段关系与训练内秩目标比较报告_20261109.md) |
| `spearman_sequence_research_20261109_r1` | 七臂630份开发、21份冷复跑；共享核、位点核、RNA冻结/随机/末端适配/排序适配均未超过P_B；完整负结果 | [中文报告](D:/PyCharm_/FAD_clean/docs/汇报/固定标签序列核与RNA结构适配结果_20261109.md) |
| `ksite_saved_rank_diagnostic_20261110` | 七臂中P_B、K_SITE、K_SHARED的270份保存预测分层；新增拟合、预测、测量0 | [中文报告](D:/PyCharm_/FAD_clean/docs/汇报/K_SITE与P_B排序分层诊断及下一步方案_20261110.md) |
| `spearman_jenga_20261110_r1` | 最新三臂270份正式预测、9份完整冷复跑；Jenga三任务均低于P_B和K_SITE；完整负结果 | [中文报告](D:/PyCharm_/FAD_clean/docs/汇报/Jenga核与K_SITE及P_B三臂比较完整报告_20261110.md) |

这些负结果只限定对应冻结配方，不证明所有核、RNA表示或排序学习都无效；但不能原样重跑后称为新的优化方向。

### P_B已有100划分确认，不能误写为“尚未确认”

原确认每类任务100划分，OLD同时保留T_OLD，因此共700份外层评价。决定见[confirmation_decision.json](D:/PyCharm_/FAD_clean/reports/spearman_gain_20261109_r1/confirmation_decision.json)。

| 任务 | T_OLD平均Sp | T_B平均Sp | P_B平均Sp | P_B−T_B及95%划分区间 |
|---|---:|---:|---:|---|
| OLD | 0.505618 | 0.510796 | 0.519160 | +0.008365 [0.006805, 0.009927] |
| NEW | 不适用 | 0.491652 | 0.498824 | +0.007172 [0.003871, 0.010483] |
| A_GROUP | 不适用 | 0.493849 | 0.498137 | +0.004288 [0.000888, 0.007565] |

OLD相对T_OLD的总收益为+0.013542 [0.011693, 0.015364]；同模型加入N的数据收益为+0.005177 [0.003680, 0.006658]。确认门槛通过属于固定数据内部增益确认，没有新增盲测，也未达到0.60。

历史约6倍耗时来自上下文＋预测过程：OLD同划分P_B/T_B中位比6.24，NEW 6.02，A_GROUP 6.65。P_B权重初始化在上下文里，TabICL驻留加载单列；完整冷部署当时未测。不能把它写成纯前向倍数或与最新Jenga冷成本混用。

## 5. 为什么“新增900条提升0.093”与“原30划分只提升0.0012”并不矛盾

| 评价 | 查询对象 | 加数据前后训练 | 同测试集Sp变化 |
|---|---|---|---|
| 早期N域30划分 | N900中留出的180条 | D0 2004 → D0 2004＋其余N720 | 0.413653 → 0.506914，+0.093260 |
| 原30划分桥接 | D0留出的401条 | D0 1603 → D0 1603＋N900 | 0.515081 → 0.516272，+0.001191，95%区间跨0 |
| 后续100划分OLD确认 | 新一组D0留出401条 | 同上 | 0.505618 → 0.510796，+0.005177，95%区间为正 |

新域标签有助于同源N查询，不代表同等改善原D0局部排序。原100划分诊断中，99.975%的OLD测试出现原本已有3位以内训练近邻；N只在1.31%的测试出现中进一步缩短最近距离。D0有24种A、1885种B，N有601种A、869种B；两批共有11种A、86种B。900条拓展了较宽片段空间，没有成套覆盖每个旧难点附近的局部B变体。

新增N净纠错主要来自真值差大于6的对；真值差不超过3的对并未普遍改善。较远训练例也能改变模型排序，所以近邻距离不是全部因果解释。后来的七臂30划分诊断中“更近近邻占1.11%”来自另一组划分，不能与原100划分的1.31%混写。

用户原来按预估收益设计900条，并不意味着设计目标同时覆盖“发现低GBSA候选”“拓宽新片段”“修复旧域细粒度排序”三个目标。当前证据不要求用户必须补新序列；暂不能补标签是当前现实约束，下一项方法研究应明确能利用什么现有证据，而不是保证某个方案必然达到0.60。

## 6. 已保存诊断对下一步的启示

以下数值来自七臂任务的保存预测诊断，不能冒充最新Jenga分层结果。

- K_SITE相对K_SHARED的OLD收益+0.011488，主要由最近训练距离2、3的区域贡献；位点异质性有用，但仍不及P_B。
- OLD中K_SITE纠正P_B的111022次错序，同时新增128001次，净增16979次；共同错误占P_B错序的85.54%，模型间预测排序平均Sp为0.9442。这些是重复划分的样本对出现次数，不是独立测量数。
- OLD最近训练距离1、2、3的层内Sp均低于P_B。距离3对总体差距贡献约51%，距离1也明显退步，问题不能仅归结为距离远。
- OLD仅A已见、B未见的测试出现占86.39%，承担87.51%的P_B秩损失。损失占比接近样本占比，不能据此声称“87.51%的错误由B未见造成”。
- 有1866个独立序列对在至少5次共同测试中，两个模型共同错排至少80%，且真值差至少3。即使严格要求两端最近训练距离≤2、A/B分别已见，仍有20对顽固错误。它们用于提出假设，不证明噪声上限或不可学习性。
- 独立序列平均秩损失最高的约10%承担45.44%损失。此为看过真值后的定位，不能直接拿这些ID训练门控或选参数后再用原测试成绩宣称泛化提升。

“A/B分别已见”可以来自两个不同训练序列，不等于完整A×B组合已经见过。测试对之间距离与每条查询到训练集的距离也必须分开。

七臂的P_B OLD为0.518519，最新Jenga批次为0.517432，原100确认为0.519160；它们是不同划分上的同一冻结流程。0.515、0.519之间的变化不能当作新方法增益，必须使用当前任务的同划分对照。

## 7. 最新Jenga任务：结果、预算和停止状态

任务：`spearman_jenga_20261110_r1`。最终状态：**COMPLETE_NO_ELIGIBLE_CANDIDATE**。主矩阵270/270，冷复跑9/9，合成查询15/15；保存数组独立复算PASS，完整回收COMPLETE。

### 精确范围

OLD每折D0训练1603＋N900，测试401条D0。NEW每折D0全量2004＋N720，测试180条N。A_GROUP测试N中未见A家族，训练排除全部同A记录；实际训练2333–2722条、测试175–199条。

划分种子：OLD 71110001–71110030，NEW 71210001–71210030，A_GROUP 71310001–71310030。每任务首划分三臂各进行一次完整冷复跑；模型seed固定20261030。

K_SITE与Jenga固定EpiK提交`08b5755779b27f307a0ed5ee5c2a1e9c4beb71ad`，12位ACGU独热、FP64、训练内均值与总体标准差、Adam 0.05、200步末步输出。初始信号方差1、噪声方差0.1、jitter 1e-6，各位初始相关q=10^(-1/12)，Jenga四碱基初始概率均0.25，与K_SITE匹配初始协方差。没有外测选步、调参或目标搜索。

| 任务 | P_B Sp | K_SITE Sp | Jenga Sp | Jenga−P_B | 95%配对区间 | 胜/平/负 |
|---|---:|---:|---:|---:|---|---|
| OLD | 0.517432 | 0.501661 | 0.492648 | −0.024784 | [−0.029924, −0.019842] | 1/0/29 |
| NEW | 0.487631 | 0.474257 | 0.449294 | −0.038337 | [−0.047308, −0.029016] | 2/0/28 |
| A_GROUP | 0.494495 | 0.480572 | 0.465716 | −0.028779 | [−0.039252, −0.019018] | 3/0/27 |

Jenga−K_SITE分别为−0.009013、−0.024963、−0.014856，三个区间上界也都小于0。碱基身份自由度增加没有改善本配方的测试排序。不能仅凭测试退步断言根因一定是过拟合。

唯一晋级门槛是Jenga相对P_B：OLD平均ΔSp≥0.010、95%配对区间下界>0、至少18/30获益；NEW/A_GROUP的ΔSp区间下界≥−0.010；各任务平均top10召回差≥−0.010、best10 regret增加≤0.5。OLD均值、区间、胜率和召回，以及NEW/A_GROUP的Sp保护未通过。因此本轮停止，无100划分确认或部署。

OLD的best10 regret差−0.076446、NEW的top10召回差+0.012963是局部指标取舍，不能抵消整体排序下降。保留P_B的OLD距0.60为0.082568；0.60仍为目标，未测得标签噪声上限。

### 完整成本

| 项目 | 实际值 |
|---|---:|
| 模型进程累计墙钟 | 5014.439秒，1.393小时 |
| 冻结起点至远端完成主动墙钟 | 5141.121秒 |
| 模型进程CPU累计 | 4820.077秒 |
| 采样GPU进程显存峰值 | 2.533 GiB |
| 采样模型进程树RSS峰值 | 4.037 GiB |
| 远端保存数组复核 | 46.371秒 |
| 本地独立交付复算 | 2.274秒 |
| 归档下载与解包核验 | 86.543秒 |
| 失败模型调用/实测失败模型耗时 | 0 / 0秒 |

预算为模型阶段6小时、主动执行8小时、单GPU模型进程、CPU辅助≤2、GPU≤28GiB、RSS≤24GiB；已经结题，未用余额不转移给新任务。

实际调用恰为冻结矩阵：P_B 94次上下文、98次预测、784视图；两个核188次拟合、196次预测、37240个优化步；总计282次拟合/上下文、294次逻辑预测。审计新增模型调用0。

| 任务 | P_B完整冷秒 | K_SITE完整冷秒 | Jenga完整冷秒 |
|---|---:|---:|---:|
| OLD | 22.167 | 52.398 | 55.468 |
| NEW | 21.780 | 59.983 | 57.657 |
| A_GROUP | 19.025 | 48.503 | 49.683 |

逐任务配对冷成本比中位数：K_SITE/P_B=2.549，Jenga/P_B=2.611。每任务每臂仅一次预定冷测量，不是30次冷计时。9份复跑预测与对应开发预测最大绝对差均为0。

冷流程包括新进程启动、导入、读取数据及权重、编码、拟合、预测和记录。内部CUDA事件累计不能与模型进程墙钟相加，也不等于GPU持续忙时。准备前人工耗时、历史全部研究成本、纯GPU忙时等未测项继续保留null。

## 8. 本地证据和远端环境

### 最新任务文件导航

| 内容 | 路径 |
|---|---|
| 结果索引 | [README.md](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/README.md) |
| 冻结记录 | [Jenga三臂冻结记录](D:/PyCharm_/FAD_clean/docs/项目记录/04_执行与资源/Jenga核与K_SITE及P_B三臂冻结记录_20261110.md) |
| 精确计划与划分 | [frozen_plan.json](D:/PyCharm_/FAD_clean/configs/experiments/spearman_jenga_20261110_r1/frozen_plan.json)、[splits.json](D:/PyCharm_/FAD_clean/configs/experiments/spearman_jenga_20261110_r1/splits.json)、[seed_occupancy.json](D:/PyCharm_/FAD_clean/configs/experiments/spearman_jenga_20261110_r1/seed_occupancy.json) |
| 270份主指标与配对比较 | [development_metrics.csv](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/development_metrics.csv)、[development_paired.csv](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/development_paired.csv) |
| 当前三臂距离/覆盖记录 | [development_strata.csv](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/development_strata.csv)、[聚类描述区间](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/development_cluster_intervals.json) |
| 每份预测和拟合记录 | [units目录](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/units) |
| 物理账、单元账、冷成本 | [physical_process_costs.csv](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/physical_process_costs.csv)、[complete_unit_costs.csv](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/complete_unit_costs.csv)、[cold_repeat_costs.csv](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/cold_repeat_costs.csv) |
| 成本范围与调用账 | [complete_cost_account.json](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/complete_cost_account.json)、[development_calls.json](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/development_calls.json) |
| 科学范围与交付决定 | [delivery_scope_decision.json](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/delivery_scope_decision.json)、[delivery_complete.json](D:/PyCharm_/FAD_clean/reports/spearman_jenga_20261110_r1/delivery_complete.json) |
| 本地独立复算与回收回执 | [delivery_review.json](D:/PyCharm_/FAD_clean/evidence/spearman_jenga_20261110_r1/delivery_review.json)、[delivery_receipt.json](D:/PyCharm_/FAD_clean/evidence/spearman_jenga_20261110_r1/delivery_receipt.json) |
| 归档与原始回收目录 | [delivery.tar.gz](D:/PyCharm_/FAD_clean/evidence/spearman_jenga_20261110_r1/delivery.tar.gz)、[recovered目录](D:/PyCharm_/FAD_clean/evidence/spearman_jenga_20261110_r1/recovered) |
| 原运行终态 | [DONE](D:/PyCharm_/FAD_clean/runs/spearman_jenga_20261110_r1/DONE)、[最后保存状态](D:/PyCharm_/FAD_clean/evidence/spearman_jenga_20261110_r1/latest_status.json) |
| 实现 | [源码目录](D:/PyCharm_/FAD_clean/scripts/reproduction/spearman_jenga_20261110_r1)、[远端工具](D:/PyCharm_/FAD_clean/tools/spearman_jenga_remote_20261110_r1.py)、[本地交付程序](D:/PyCharm_/FAD_clean/tools/finalize_spearman_jenga_20261110_r1.py) |

原包共3383文件、1122503790字节，压缩归档852912997字节。主预测、冷复跑、视图/核状态、精确索引、环境和成本证据已本地保存。无需为查结果重新连接服务器或重新回收。

最新保存的远端状态为`DONE`且`running=false`；progress中仍显示最后一个repeat单元不表示尚在运行，完成性以终态、完整单元数和交付决定为准。

### 5090环境供后续另行授权任务参考

- 最新独立工作区：`/home/hzeng/project/FAD_SPEARMAN_JENGA_20261110_R1`。
- 冻结Python：`/home/hzeng/envs/tabpfn35_native_20261028/bin/python`。
- 数据与TabPFN资产身份根：`/home/hzeng/project/FAD_REFRESH_20261021`。
- EpiK依赖根：`/home/hzeng/project/FAD_SPEARMAN_SEQUENCE_RESEARCH_20261109_R1/external/spearman_sequence_research_20261109_r1`，包含固定提交源码和独立deps。
- 本轮GPU UUID：`GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2`。它只表示历史实际使用设备，不保证未来空闲或继续分配。
- 连接复用项目现有remote工具，不打印、复制或写入交接文档中的凭据。无需修改共享环境、网络设置或使用UU。
- 未来获批运行须先检查共享负载；单GPU、CPU与内存边界按新冻结任务执行，不结束别的任务。Linux长任务使用已有runner、nohup和检查点。

只读本地状态的示例，不加载模型：

```powershell
Set-Location -LiteralPath 'D:\PyCharm_\FAD_clean'
Get-Content -LiteralPath 'reports/spearman_jenga_20261110_r1/delivery_complete.json' -Raw
Get-Content -LiteralPath 'evidence/spearman_jenga_20261110_r1/delivery_review.json' -Raw
Get-Content -LiteralPath 'reports/spearman_jenga_20261110_r1/complete_cost_account.json' -Raw
```

## 9. 下一对话应接着解决什么

目前没有已经证明能将OLD从约0.52推到0.60的方法。用户无法补标签，因此不把64条局部试点列成当前执行任务。Jenga已否定本轮升级资格，继续增加同类核自由度、按外测试挑家族、融合权重或训练步数，均不是已有证据支持的后续动作。

建议下一次先讨论一项零模型调用的诊断是否有价值：联合读取本轮保存的训练目标轨迹、核参数、预测和分层记录，回答Jenga在优化末期是否趋稳、相对K_SITE新增的错误集中在哪些距离和片段区域、与P_B共同错误是否仍占主体。根据结果判断是存在一个可验证的训练/正则假设，还是应停止这条核路线。该诊断尚未执行，不应预写其结论，也不要把CPU复算改成模型重放。

若用户再授权新实验，先明确一个与已完成方法不同的机制假设，固定唯一主要比较、OLD增量与NEW/A_GROUP保护、成本和停止条件。训练内选择与外测试诊断分开；新100划分依然不是新增盲测。不要保证0.60，也不要用不断增加候选数替代假设检验。

### 已知解释限制

重复划分共享相同标签，区间主要描述固定表下的划分稳定性；聚类描述区间条件于已保存模型。覆盖与错误相关不能当作补标签的因果收益。标签噪声、测量流程差异与方法先验的贡献尚未分离。原表物理单位字符串和独立测量QC材料不充分，不能自行补写。训练内秩损失改善、静态top10指标和真实发现效率不能互相替代。

更早3080逐列批、五臂选样、TabPFN接口修复等属于已归档的历史背景；需要其结论时读对应报告，不重新启动旧监控或旧模型。早期记忆或2026-10-30交接中的“P_B尚无100划分确认”“Jenga待执行”等描述，均不能覆盖本交接所引用的当前完成记录。

## 10. 可直接粘贴到新对话的开场指令

```text
请接任 D:\PyCharm_\FAD_clean 的固定标签Spearman优化研究。

先完整阅读：
D:\PyCharm_\FAD_clean\AGENTS.md
D:\PyCharm_\FAD_clean\docs\项目记录\06_交接与决策\固定标签Spearman优化交接_截至Jenga三臂结题_20261110.md
并按交接文档的顺序读取最新报告与机器可读完成记录。

当前D0=2004、N=900，149nt，A=115–119、B=133–139，目标为独立gbsa。
我暂时不能补标签，只能优化现有方法。P_B已有固定数据内部100划分确认，仍为科研回归候选；Jenga三臂任务已完整结题且未晋级，原包和独立复算均已完成。

本次先学习接任，汇报现状和你建议的下一步。不要重复启动已结题实验；不新增拟合、模型预测、测量、候选或监控，不动R100，不改活动数据或部署模型。后续具体执行范围以我新给的指令为准。
```
