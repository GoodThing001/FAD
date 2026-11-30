# 独立TabPFN‑3.5 Base原生回归与TabICL对照

状态：**NOT_COMPLETE**。当前数据为2004条149nt序列，目标独立gbsa最小化。主矩阵已保存0/180份预测；累计上下文尝试3/220，预测尝试5/226，逻辑视图计费40/1808。

## 未完成范围

RuntimeError('model action failed synthetic_P')。缺失单元不填0，不计算不完整矩阵的总体收益或晋级结论。失败日志、已完成预测和累计调用保留。

## 接口与隔离

固定软件9.0.0、官方提交c70b6ef0488858d32244c52222abfc0c5be207d6、唯一Base权重及固定仓库revision。P12明确数值；C12显式12列类别，类别字典仅由每次训练部分拟合，未知类别编码−1。8视图FP32、无微调。每个动作使用独立上下文；训练统计、类别字典与权重在查询变化前后核对，原尺度均值从保存的视图和分布桶数组独立复算。

官方来源：[固定源码](https://github.com/PriorLabs/TabPFN/tree/c70b6ef0488858d32244c52222abfc0c5be207d6)、[固定模型仓库](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)。权重可公开直接访问，不需要人工账户操作。

## 完整成本与资源

| model_process_wall_seconds | full_child_CPU_seconds | task_elapsed_seconds | GPU_ledger_seconds | max_sampled_GPU_process_GiB | max_sampled_tree_RSS_GiB | shared_asset_download_seconds | environment_prepare_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 51.047542 | 48.889241 | 14341.456884 | 51.047542 | 2.740234 | 2.747864 | 51.194825 | 33.915484 |

每个主单元均在新进程中读取数据和通用权重、编码、建立训练上下文、预测并保存，进程启动和退出计入完整冷墙钟。共享服务器的操作系统文件缓存没有清除；该口径指进程与上下文冷启动。逐种子候选/T比值再取中位数，未使用比值之和或均值时间之比。三预定随机种子的单条与401条冷部署另有18个完整动作。阶段内部计时从属于进程总时长，不重复相加；单GPU顺序运行，独立重复/合成预检/计时分列。缺失项保持null。准备、资产、失败、主开发及审计账单独保存。

## 材料与适用范围

- [冻结方案](../../configs/experiments/tabpfn35_native_recovery1_20261028/frozen_plan.json)与[精确划分](../../configs/experiments/tabpfn35_native_recovery1_20261028/shared_outer_splits.json)。
- [逐种子指标](../../reports/tabpfn35_native_recovery1_20261028/per_seed_metrics.csv)、[物理动作成本](../../reports/tabpfn35_native_recovery1_20261028/physical_action_costs.csv)、[累计调用账](../../reports/tabpfn35_native_recovery1_20261028/call_ledger.json)。
- [机读阶段决定](../../reports/tabpfn35_native_recovery1_20261028/stage_decision.json)，逐动作证据位于reports/tabpfn35_native_recovery1_20261028/actions/。

第十二轮仍为CLOSED_FAILED_IMPLEMENTATION；五臂KB比较及其未决成本保持原结论。此处仅为当前同表数据的代理回归开发，不是100新种子确认，不评估新序列或真实实验收益。
