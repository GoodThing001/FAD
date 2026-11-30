# 独立TabPFN‑3.5 Base原生回归与TabICL对照

状态：**NOT_COMPLETE：技术预检隔离检查未验收，正式开发未启动。**

固定版本与唯一Base权重已取得，独立环境可导入TabPFN9.0.0。T的完整合成预检已完成；P已建立上下文并返回首次401条合成查询预测，输出有限、精度和8视图可核对，但项目执行层的训练状态不变断言未通过。C尚未建立模型上下文。180份真实GBSA开发预测、18份独立重复和18项冷计时均未执行，因此没有P−T、C−T的科学效果结论或成本资格结论。

本批没有修改第十二轮关闭状态、五臂KB结果和未决成本，当前有限池TabICL动态贪心T保持不变。

## 固定身份与已准备范围

| 项目 | 固定内容与核对结果 |
|---|---|
| 活动数据 | fad_latest_20261021；2004条唯一149nt序列；独立gbsa最小化 |
| 规范数据 | data/latest_20261021/dataset.csv；经active_dataset.json及registry.csv解析并核对 |
| 设计位点 | 一基115–119、133–139；参考采用当前reference.json |
| T | TabICL2.2.0；提交c91f00df184a5097e584cb376f7e699e9f3444c4；原通用v2回归权重；48列P12；固定8视图与既有FP32推理配方 |
| P | TabPFN9.0.0；48列ACGU独热；categorical_features_indices=[]；MIN_UNIQUE_FOR_NUMERICAL_FEATURES=0 |
| C | 同一TabPFN9.0.0及Base权重；12列ACGU字符串；全部12列显式类别 |
| PFN固定源码 | c70b6ef0488858d32244c52222abfc0c5be207d6 |
| PFN固定资产 | Prior-Labs/tabpfn_3_5；revision 06bf2ba35c80a92a3b9abb436b99cf49e7a0365e；tabpfn-v3.5-20260909.safetensors |
| PFN原生接口 | create_default_for_version(ModelVersion.V3_5,...)；本地权重、8 estimators、FP32、fit_preprocessors、tuning_config=None；原尺度回归均值 |
| 随机开发范围 | 181001–181030，精确1603训练/401测试 |
| 分组开发范围 | 183001–183030，按第一片段整组隔离；实际训练1510–1674行，测试数量随划分变化 |
| 预定重复 | 181001、181015、181030、183001、183015、183030，三个流程完整重复 |
| 预定冷计时 | 181001、181015、181030，三个流程各单条及401条 |

种子占用核对未发现冲突，60份精确划分在评分前保存。输入、模型种子和划分种子各有固定随机源；旧接口使用SeedSequence派生的uint32，不替换合法default_rng长种子。

官方来源为[固定TabPFN源码](https://github.com/PriorLabs/TabPFN/tree/c70b6ef0488858d32244c52222abfc0c5be207d6)及[固定模型revision](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)。本次访问核对得到仓库非gated，固定权重可公开直接下载，无人工登录或条款操作阻断。文件大小876,027,932字节，身份与官方资产记录一致。

独立环境位于服务器`/home/hzeng/envs/tabpfn35_native_20261028`。TabPFN9.0.0与skrub0.10.0安装在私有环境；数值依赖只读复用现有环境。torch2.9.1+cu130、numpy2.2.6、pandas2.3.3、scikit-learn1.7.2、scipy1.15.3、einops0.8.1保持原版本，共享TabICL环境没有升级或改写。

依据：[冻结机读方案](../../../../configs/experiments/tabpfn35_native_20261028/frozen_plan.json)、[中文冻结范围](../../../../configs/experiments/tabpfn35_native_20261028/README.md)、[种子占用](../../../../configs/experiments/tabpfn35_native_20261028/seed_occupancy.json)、[精确索引](../../../../configs/experiments/tabpfn35_native_20261028/shared_outer_splits.json)、[环境锁](../../../../reports/tabpfn35_native_20261028/environment_lock.json)、[资产访问](../../../../reports/tabpfn35_native_20261028/asset_access_local.json)。

## 实际完成与未完成

| 阶段 | 计划上下文/predict/视图 | 实际尝试 | 实际验收与范围 |
|---|---:|---:|---|
| 合成预检 | 3 / 9 / 72 | 2 / 4 / 32 | T完整；P首次预测返回但隔离检查未通过；C未执行 |
| 正式开发 | 180 / 180 / 1440 | 0 / 0 / 0 | 0/180预测 |
| 独立模型重复 | 18 / 18 / 144 | 0 / 0 / 0 | 未执行 |
| 完整冷计时 | 18 / 18 / 144 | 0 / 0 / 0 | 未执行 |
| 累计 | 219 / 225 / 1800 | **2 / 4 / 32** | 上下文完成2；通过执行层验收的predict为3、视图24 |

P的原生predict确已返回并保存401个数值，其8视图不因验收失败退款。调用账中的predict_completed=3表示执行层完整验收后的数量；原生返回且已保存的predict实际为4。两种口径均保留，不能把P失败动作当作未发生。

固定合成输入为default_rng(202610281801)生成2004条12位ACGU编码，转48列P12及12列C12；default_rng(202610281802)生成独立标准正态标签；前1603行训练、后401行查询。三个查询依次为原401条、固定首条、第一位碱基循环改变后的合法401条。没有计算合成Spearman或用合成表现选择配方。

无权重加载的schema检查已完成：P12二值列保持数值；C12显式类别，字典由训练输入拟合，未见类别编码−1；配置按语义处理tuple/list及None。C的真实模型上下文与预测未运行，不能从静态检查推定完整C流程已通过。

依据：[无模型检查](../../../../reports/tabpfn35_native_20261028/no_model_contract_checks.json)、[原生schema检查](../../../../reports/tabpfn35_native_20261028/native_static_checks.json)、[累计调用账](../../../../reports/tabpfn35_native_20261028/call_ledger.json)、[180单元范围表](../../../../reports/tabpfn35_native_20261028/delivery_review/main_matrix_scope_180.csv)。

## 阻断点与独立数值复核

失败位置为执行层`adapters.py`的PFN.predict，在原生predict返回并保存预测数组后，断言`training_snapshot_unchanged`。实际记录为false。与此同时，输出形状、有限性、视图数与FP32观察均符合预定值。

| 检查 | T | P首次401条 |
|---|---|---|
| 输出形状 | 401 | 401 |
| 输出有限 | 是 | 是 |
| 保存视图 | 8 | 8 |
| 均值独立重建最大绝对误差 | 0 | 3.21296×10⁻⁸ |
| 8视图均值与输出最大绝对误差 | 0 | 4.84288×10⁻⁸ |
| 模型输入和参数FP32 | 既有固定Runtime/Recorder | 8次前向观察均为FP32 |
| 梯度/AMP | inference模式 | 8次前向均无梯度、无AMP |
| 查询隔离验收 | 原401、单条、改变401全部完成 | 未通过首个预测后的状态比较 |
| 单条相对批量差 | 3.35276×10⁻⁸ | 未测 |

P的原尺度均值按官方分布聚合规则独立重建：8视图概率转换到共同桶边界后平均，再由原尺度桶均值计算回归均值。独立复核使用NumPy并重新计算两端半正态桶均值，没有加载模型或追加predict。保存的聚合log概率中有4922个负无穷，对应零概率桶；没有NaN或正无穷，最终预测全部有限。这些负无穷不是本次断言失败的触发条件。

**当前不能确定具体哪个训练状态字段发生变化。** 执行层保存了状态比较结论false，但没有保留逐字段的前后快照和差异路径，无法从现有证据区分真实训练统计变化、延迟执行状态变化或比较实现问题。因此既不能称发生了查询泄漏，也不能称隔离已经通过，更不能把本次作为TabPFN效果负结果。

源码中，固定`fit_preprocessors`引擎在predict路径调用`_maybe_run_gpu_preprocessing`，传入`num_train_rows=X_train.shape[0]`。这说明后续隔离记录需要明确区分训练统计、训练样本缓存和执行态；仅凭该源码不能证明本次失败根因已定位。最小必要修复范围是记录训练均值/尺度、类别词典、缓存训练X/y及具体差异字段，并核对原生GPU预处理实际使用训练前缀的来源；不得直接取消断言、忽略真实变化或修改官方算法。

P的最终参数状态复核没有执行到，不能把“无梯度前向观察”扩写成全部权重状态验收完成。其单条和改变查询检查也仍未完成。

依据：[失败现场](../../../../reports/tabpfn35_native_20261028/actions/synthetic_P/FAILED.json)、[实际精度和状态观察](../../../../reports/tabpfn35_native_20261028/actions/synthetic_P/original/forward_precision_actual.json)、[保存公式独立复算](../../../../reports/tabpfn35_native_20261028/delivery_review/saved_numeric_reconstruction.json)、[T数组审计](../../../../reports/tabpfn35_native_20261028/actions/synthetic_T/independent_array_audit.json)。

## 完整成本和预算结余

本次使用物理GPU1，启动准入时可用显存18.911GiB；未终止或抢占其他任务。单GPU模型进程顺序执行，CPU线程设为1。执行器监测本任务完整进程树RSS及GPU进程显存；本次没有触发资源边界。

| 实际物理动作 | 完整进程墙钟秒 | 完整CPU秒 | ru_maxrss峰值GiB | GPU进程采样峰值GiB | Torch分配峰值GiB | 状态 |
|---|---:|---:|---:|---:|---:|---|
| T合成完整预检 | 14.609093 | 13.984385 | 1.558575 | 0.779297 | 见组件记录 | 完整验收 |
| P合成预检动作 | 22.183542 | 21.287743 | 2.743088 | 2.740234 | 1.393139 | 失败成本保留 |
| 合计物理执行 | **36.792635** | **35.272128** | 峰值不相加 | 峰值不相加 | 峰值不相加 | 不是三个流程的部署比较 |

GPU阶段按模型子进程启动至退出保守累计36.792635秒，包含导入、加载、预处理、预测、保存及执行层记录，不能等同于纯GPU内核时间。T的三次预测CUDA事件为2173.878、421.471、643.966毫秒，事件包围区域含同步及记录相关工作，亦不当作纯内核求和。P在断言处退出，CUDA结束事件和单独predict结束计时缺失，保持null，不从整体时长反推伪造实测值。

T组件：构造6.824698秒，含权重加载1.195782秒；fit0.661372秒；原401条、单条、改变401条预测分别2.174193、0.421713、0.644106秒。P构造4.905823秒、fit5.897194秒；更细加载/首次预测组件缺失。父动作和内部阶段是包含关系，不能重复相加。

准备成本单列：源码下载1.305425秒，唯一权重下载51.194825秒，独立环境准备33.915484秒。这些不是部署时权重冷加载的替代。网络专属等待没有独立计量，保持null；主动执行起点与原预算没有重置。本地交付复算时主动累计约3621.78秒，具体时间点见成本记录。

物理执行账保留T有效合成检查与P失败检查；各臂独立科学运行成本因正式开发未执行而未知。不存在可以报告的P/T、C/T冷成本比，也不存在单条/401条冷部署60秒资格结论。两个合成动作不能替代预定三随机种子的完整冷计时。

| 预算 | 上限 | 已用 | 结余 |
|---|---:|---:|---:|
| 上下文尝试 | 219 | 2 | 217 |
| predict尝试 | 225 | 4 | 221 |
| 逻辑视图计费 | 1800 | 32 | 1768 |
| GPU模型阶段秒 | 86400 | 36.792635 | 86363.207365 |

在保留P失败尝试、合法复用T已通过预检的前提下，若为P用新上下文重新完成三个合成查询，并执行C预检及原全部主矩阵、重复、冷计时，累计至少需要**220次上下文、226次predict、1808视图**。相对冻结调用上限至少缺1次上下文、1次predict、8视图。时间结余不能抵消调用超额；本批没有静默重试、减掉审计或计时，也没有申请外的预算扩展。

依据：[物理动作账](../../../../reports/tabpfn35_native_20261028/physical_action_costs.csv)、[逐组件观察](../../../../reports/tabpfn35_native_20261028/delivery_review/component_costs_observed.csv)、[成本范围](../../../../reports/tabpfn35_native_20261028/delivery_review/cost_scope.json)、[剩余预算及缺口](../../../../reports/tabpfn35_native_20261028/delivery_review/stage_decision.json)。

## 科学判断与阶段决定

P−T、C−T两项主要比较均为**未评估**，不能解释为没有收益。随机/分组Spearman、顶部发现、距离分层、MAE和RMSE没有真实开发预测可计算；对应缺失保留null。科学收益、成本资格、确认申请资格全部未判定，100新种子确认没有启动。

现有材料可支持：固定资产访问与独立环境准备可行；P12原生数值语义已核对；P首次原生均值预测可返回并独立重建。现有材料不支持：完整P或C流程可用、查询隔离通过、比T更优、成本达标或可直接替换动态贪心T。

下一步的技术前提是训练状态差异能被明确记录和解释，随后完整通过原合成检查。任何续跑都必须保留本失败包和已用调用，解决上述至少1上下文/1predict/8视图的累计缺口；本次没有启动续跑，也没有将修复猜测写成验收通过。

## 文件与范围索引

- [机读交付阶段决定](../../../../reports/tabpfn35_native_20261028/delivery_review/stage_decision.json)
- [独立保存记录复核](../../../../reports/tabpfn35_native_20261028/delivery_review/independent_review.json)与[本地范围审计](../../../../reports/tabpfn35_native_20261028/local_independent_review.json)
- [两项主要比较及表示诊断缺失范围](../../../../reports/tabpfn35_native_20261028/delivery_review/paired_comparison_scope.csv)
- [180份主预测预定身份及未执行原因](../../../../reports/tabpfn35_native_20261028/delivery_review/main_matrix_scope_180.csv)
- [18项冷计时未执行范围](../../../../reports/tabpfn35_native_20261028/delivery_review/cold_timing_scope_18.csv)
- [源码说明](../../../../scripts/reproduction/tabpfn35_native_20261028/README.md)
- [原始run失败标记](../../../../runs/tabpfn35_native_20261028_execution/FAILED)
- [独立回收的原包](../../../../evidence/tabpfn35_native_20261028/delivery_20261028/remote_delivery.tar.gz)，含远端原始报告、配置、源码、日志、预测、成本和关闭状态。远端原件保持不变。

本次完成失败现场和范围交付后停止。第十二轮仍为CLOSED_FAILED_IMPLEMENTATION；五臂KB比较、其未决成本及第十六轮既有终态均保持原记录。
