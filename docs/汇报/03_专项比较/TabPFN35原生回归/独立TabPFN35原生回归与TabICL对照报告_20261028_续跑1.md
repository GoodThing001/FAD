# 独立TabPFN‑3.5原生回归：有界诊断修订结果

状态：**NOT_COMPLETE**。一次替换P上下文已建立，但在首次预测前构造状态快照时报错；未调用本次P的原生predict，未启动C预检和正式开发。原失败包、T已通过的合成预检、全部旧调用与时间均已保留并继承。本次执行层错误发生后停止，没有第二次替换调用。

P−T、C−T的科学效果仍为**未评估**。没有真实开发预测，不计算总体Spearman、顶部发现、距离分层或晋级结论。

## 诊断获得的具体证据

固定官方源码为c70b6ef0488858d32244c52222abfc0c5be207d6；软件9.0.0及唯一3.5 Base权重保持不变，未修改官方算法、推理配方或输入。数据仍为fad_latest_20261021的2004条149nt，独立gbsa最小化。随机181001–181030与分组183001–183030的精确索引与原批逐项相同。

在不加载权重、不中断其他任务的CPU诊断中，使用保存的合成P12及官方EncodeCategoricalFeaturesStep复现：该类覆盖fit_transform，返回时未经过基类_validate_added_data；首次transform调用基类验证后新增两个字段。

| 具体字段 | fit_transform后 | 首次transform后 | 官方语义 |
|---|---|---|---|
| n_added_columns_ | 不存在 | None | 记录是否新增列；该流程没有新增列 |
| modality_added_ | 不存在 | None | 记录新增列的modality；该流程没有新增列 |

对应源码：[类别步骤fit_transform](../../../../external/tabpfn35_native_20261028/TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6/src/tabpfn/preprocessing/steps/encode_categorical_features_step.py)、[基类transform与_validate_added_data](../../../../external/tabpfn35_native_20261028/TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6/src/tabpfn/preprocessing/pipeline_interface.py)。逐字段CPU前后快照与差异保存在[CPU_diagnosis/](../../../../reports/tabpfn35_native_recovery1_20261028/CPU_diagnosis/complete.json)。这些是CPU记录语义证据；本次完整模型前后快照没有成功生成，不能将该现象认定为原失败已经得到模型级根因证明。

比较器专项检查还确认：旧比较器对两个标量NaN返回不相等。新比较器可将对应标量/数组NaN视为相等，按精确dtype、shape和数值识别真实均值、数组变化，并用复制后的数组保留独立快照、用路径记录自引用。原失败状态没有逐字段保存，因此没有证据证明原对象含有触发问题的标量NaN，也没有证据将浅拷贝或自引用认定为原失败原因。

CPU检查没有调用TabPFNRegressor.fit、没有加载权重或执行模型前向。它不是完整P/C预检通过。

## 修订范围与实际阻断

独立修订源码、配置、输出均位于tabpfn35_native_recovery1_20261028目录。累计上限仅修订为220上下文、226次predict、1808视图，原24小时模型阶段和36小时主动执行起点不变。原T三次合成预测通过输入、统计和8视图保存数组核验后接收，未重建T上下文。

修订记录层准备保存目标均值/尺度、类别字典、训练X/y、schema、CPU/GPU预处理状态的独立前后快照及逐字段差异，同时透明记录CPU验证字段来源、GPU统计拟合输入、训练前缀及拟合统计输出。训练状态按精确值核对，只有具备具体源码和运行事件的验证/执行字段才能解释，其他变化必须停止。

实际替换P在fit完成后，执行首次预测前的capture_pfn→freeze时，遇到某个可调用对象的__module__为None。记录代码执行模块名与字符串拼接，抛出：

```text
TypeError: unsupported operand type(s) for +: 'NoneType' and 'str'
```

这是新增快照序列化代码的接口处理错误。栈位置在`before=self.snapshot()`，先于`m.predict(...)`。因此，本次没有新的P原生预测返回，原401条、单条和改变后的401条均未完成；也没有成功保存完整state_before/state_after和模型级差异。不能据此声称训练统计被查询污染，不能声称P/C预检通过，也不能把该失败作为TabPFN预测效果负结果。

下一次记录实现至少需要把可调用对象的module和qualname分别作为字段保存，允许module保持None，避免未经证据的字符串拼接；应先用实际官方CPU预处理对象完成完整快照序列化及往返检查，再涉及模型。该建议未在本run继续实施或验证，未新增模型调用。

依据：[替换P失败记录](../../../../reports/tabpfn35_native_recovery1_20261028/actions/synthetic_P/FAILED.json)、[冻结执行源码](../../../../scripts/reproduction/tabpfn35_native_recovery1_20261028/state_record.py)、[拟合实际契约](../../../../reports/tabpfn35_native_recovery1_20261028/actions/synthetic_P/fitted_contract_actual.json)、[原始run标记](../../../../runs/tabpfn35_native_recovery1_20261028_execution/FAILED)。

## 累计调用与完成范围

| 项目 | 原批已用 | 本次新增 | 累计 | 修订上限 |
|---|---:|---:|---:|---:|
| 上下文尝试 | 2 | 1 | 3 | 220 |
| 上下文完成 | 2 | 1 | 3 | 220 |
| predict尝试 | 4 | 1 | 5 | 226 |
| 执行层验收完成predict | 3 | 0 | 3 | 对应全部预定有效预测225 |
| 已计费逻辑视图 | 32 | 8 | 40 | 1808 |
| 执行层验收完成视图 | 24 | 0 | 24 | 对应全部预定有效视图1800 |
| GPU模型阶段秒 | 36.792635 | 14.254907 | **51.047542** | 86400 |

predict和8视图在进入预测执行层时已经记作尝试。即使本次记录错误发生在原生predict前，也不退还这次尝试。原P失败消耗和本次失败消耗都保留，不能通过改变计账位置清零。

| 科学/验收范围 | 当前状态 |
|---|---|
| 原T合成预检 | 接收1上下文、3预测、24视图；没有重复调用 |
| 替换P三个查询 | fit完成；第一次预测前记录失败；没有完整验收 |
| C合成预检 | 未启动 |
| 180份主开发预测 | **0/180，未启动** |
| 18份独立模型重复 | 未启动 |
| 18项冷端到端计时 | 未启动 |
| P−T、C−T、P−C | 无可报告的真实开发比较 |

[180份主矩阵缺失范围](../../../../reports/tabpfn35_native_recovery1_20261028/delivery_review/main_matrix_scope_180.csv)和[比较缺失范围](../../../../reports/tabpfn35_native_recovery1_20261028/delivery_review/paired_comparison_scope.csv)使用null，不填0。少种子或未执行流程没有被写成未晋级负结果。

## 实际成本与资源

| 物理动作 | 完整进程墙钟秒 | 完整CPU秒 | ru_maxrss GiB | GPU进程采样峰值GiB | 返回码 |
|---|---:|---:|---:|---:|---:|
| 原T合成预检 | 14.609093 | 13.984385 | 1.558575 | 0.779297 | 0 |
| 原P失败预检 | 22.183542 | 21.287743 | 2.743088 | 2.740234 | 1 |
| 本次替换P失败预检 | 14.254907 | 13.617113 | 2.539024 | 1.416016 | 1 |
| 累计物理执行 | **51.047542** | **48.889241** | 峰值不相加 | 峰值不相加 | 两次失败保留 |

模型阶段按子进程启动至退出保守计量，包含导入、权重加载、预处理、记录和保存，不等同于纯GPU内核时间。本次未执行原生predict，预测CUDA结束事件及完整端到端部署计时均缺失，保持null。不同阶段组件与父进程总成本不得重复相加。

启动前物理GPU1空闲18.813GiB，主机可用内存197.899GiB；没有抢占或终止其他任务。一次只运行一个本任务GPU模型进程，未触发28GiB GPU进程或24GiB RSS上限。资源可用不等于接口验收通过。

调用结余为217次上下文、221次predict和1768视图，模型阶段结余86348.952458秒。原起点Unix1793177214.6371996与36小时截止保留。主动执行累计采用未扣除中间等待的保守自然流逝口径，不重置时钟；交付时间点和累计值在[成本范围](../../../../reports/tabpfn35_native_recovery1_20261028/delivery_review/cost_scope.json)中保存。

完整开发成本、逐种子P/T或C/T冷成本比、单条和401条60秒资格都**未确定**。本次失败动作不能替代三随机种子的预定冷流程。历史准备成本及原批资产记录保持原包；未把历史消耗填成0，也没有借用其他任务预算。

依据：[三项物理动作成本账](../../../../reports/tabpfn35_native_recovery1_20261028/physical_action_costs.csv)、[累计调用账](../../../../reports/tabpfn35_native_recovery1_20261028/call_ledger.json)、[独立预算复算](../../../../reports/tabpfn35_native_recovery1_20261028/delivery_review/independent_review.json)。

## 阶段决定

**NOT_COMPLETE，执行层记录失败后停止。** 当前只完成了CPU范围的部分原因诊断与原T结果接收，P/C完整预检和科学矩阵均未完成。原始模型输出的首次有限性及均值复算证据仍保留，但不能据此推断真实开发收益。

本次后续没有重试、没有缩减流程或种子、没有改模型参数和科学门槛，没有启动微调、确认或监控。第十二轮保持CLOSED_FAILED_IMPLEMENTATION，当前TabICL动态贪心T和五臂KB既有结论、未决成本均保持不变。

交付索引：

- [机读阶段决定](../../../../reports/tabpfn35_native_recovery1_20261028/delivery_review/stage_decision.json)
- [CPU诊断证据](../../../../reports/tabpfn35_native_recovery1_20261028/CPU_diagnosis/complete.json)
- [T接收及原失败继承](../../../../reports/tabpfn35_native_recovery1_20261028/reuse_admission.json)
- [修订配置与精确预算](../../../../configs/experiments/tabpfn35_native_recovery1_20261028/README.md)
- [原失败报告](独立TabPFN35原生回归与TabICL对照报告_20261028.md)
- [本次完整原包](../../../../evidence/tabpfn35_native_recovery1_20261028/delivery_20261028/remote_delivery.tar.gz)，含执行时源码、配置、日志、继承材料、实际契约、成本及失败标记；原包不改写。
