# 独立TabPFN‑3.5 Base原生回归与TabICL对照

状态：**COMPLETE_DEVELOPMENT**。当前数据为2004条149nt序列，目标独立gbsa最小化。主矩阵已保存180/180份预测；累计上下文尝试221/221，预测尝试227/227，逻辑视图计费1816/1816。

## 排序与顶部发现

| phase | flow | spearman | top10_recall | best10_regret | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| random | T | 0.503217 | 0.375610 | 0.963733 | 4.073242 | 5.224650 |
| random | P | 0.507897 | 0.380488 | 0.935701 | 4.043362 | 5.207832 |
| random | C | 0.509903 | 0.381301 | 0.760934 | 4.035781 | 5.203337 |
| group | T | 0.430200 | 0.331960 | 2.584854 | 4.245577 | 5.413401 |
| group | P | 0.438059 | 0.342128 | 1.972688 | 4.236658 | 5.385292 |
| group | C | 0.435556 | 0.345771 | 1.737727 | 4.232302 | 5.391704 |

随机和第一片段分组分别按30个精确配对划分汇总。重复出现的序列没有当作独立测试观测。

## 配对比较

| phase | comparison | role | n_paired_seeds | confidence | mean | median | CI_lower | CI_upper | wins | ties | losses | win_rate | top10_recall_delta | best10_regret_increase |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | P-T | primary | 30 | 0.975000 | 0.004681 | 0.004557 | 0.001614 | 0.007820 | 24 | 0 | 6 | 0.800000 | 0.004878 | -0.028032 |
| random | C-T | primary | 30 | 0.975000 | 0.006687 | 0.007149 | 0.002847 | 0.010846 | 23 | 0 | 7 | 0.766667 | 0.005691 | -0.202799 |
| random | P-C | representation_diagnostic | 30 | 0.975000 | -0.002006 | -0.002952 | -0.004407 | 0.000512 | 10 | 0 | 20 | 0.333333 | -0.000813 | 0.174767 |
| group | P-T | primary | 30 | 0.975000 | 0.007858 | 0.005141 | 0.002904 | 0.013342 | 21 | 0 | 9 | 0.700000 | 0.010167 | -0.612166 |
| group | C-T | primary | 30 | 0.975000 | 0.005356 | 0.005595 | -0.000652 | 0.010945 | 19 | 0 | 11 | 0.633333 | 0.013810 | -0.847127 |
| group | P-C | representation_diagnostic | 30 | 0.975000 | 0.002502 | 0.001463 | -0.002907 | 0.008055 | 17 | 0 | 13 | 0.566667 | -0.003643 | 0.234961 |

区间为10000次完整配对种子重采样的97.5%percentile区间，两项主要比较保持原多重比较口径。P−C仅为表示诊断。

## 科学收益、成本资格与后续身份

- P：科学收益门槛未通过；成本资格通过；随机平均Spearman 0.507897；确认申请资格不具备。冷成本比中位数2.0957，单条/401条预定冷流程最大值23.250/31.523秒。
- C：科学收益门槛通过；成本资格通过；随机平均Spearman 0.509903；确认申请资格不具备。冷成本比中位数2.0178，单条/401条预定冷流程最大值25.086/28.065秒。

原生回归证据不自动证明选样收益；当前有限池TabICL动态贪心T保持不变。没有启动确认。

![逐种子排序](../../reports/tabpfn35_native_recovery2_20261028/spearman.png)

![完整冷成本比](../../reports/tabpfn35_native_recovery2_20261028/cost_ratios.png)

## 接口与隔离

固定软件9.0.0、官方提交c70b6ef0488858d32244c52222abfc0c5be207d6、唯一Base权重及固定仓库revision。P12明确数值；C12显式12列类别，类别字典仅由每次训练部分拟合，未知类别编码−1。8视图FP32、无微调。每个动作使用独立上下文；训练统计、类别字典与权重在查询变化前后核对，原尺度均值从保存的视图和分布桶数组独立复算。

官方来源：[固定源码](https://github.com/PriorLabs/TabPFN/tree/c70b6ef0488858d32244c52222abfc0c5be207d6)、[固定模型仓库](https://huggingface.co/Prior-Labs/tabpfn_3_5/tree/06bf2ba35c80a92a3b9abb436b99cf49e7a0365e)。权重可公开直接访问，不需要人工账户操作。

## 完整成本与资源

| model_process_wall_seconds | full_child_CPU_seconds | task_elapsed_seconds | GPU_ledger_seconds | max_sampled_GPU_process_GiB | max_sampled_tree_RSS_GiB | shared_asset_download_seconds | environment_prepare_seconds | CPU_record_verification_wall_seconds | CPU_record_verification_child_CPU_seconds | inherited_model_process_seconds | new_model_process_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4934.010281 | 4804.345450 | 23409.312706 | 4934.010281 | 2.740234 | 2.785873 | 51.194825 | 33.915484 | 30.713457 | 30.668111 | 51.047542 | 4882.962739 |

每个主单元均在新进程中读取数据和通用权重、编码、建立训练上下文、预测并保存，进程启动和退出计入完整冷墙钟。共享服务器的操作系统文件缓存没有清除；该口径指进程与上下文冷启动。逐种子候选/T比值再取中位数，未使用比值之和或均值时间之比。三预定随机种子的单条与401条冷部署另有18个完整动作。阶段内部计时从属于进程总时长，不重复相加；单GPU顺序运行，独立重复/合成预检/计时分列。缺失项保持null。准备、资产、失败、主开发及审计账单独保存。

## 材料与适用范围

- [冻结方案](../../configs/experiments/tabpfn35_native_recovery2_20261028/frozen_plan.json)与[精确划分](../../configs/experiments/tabpfn35_native_recovery2_20261028/shared_outer_splits.json)。
- [逐种子指标](../../reports/tabpfn35_native_recovery2_20261028/per_seed_metrics.csv)、[物理动作成本](../../reports/tabpfn35_native_recovery2_20261028/physical_action_costs.csv)、[累计调用账](../../reports/tabpfn35_native_recovery2_20261028/call_ledger.json)。
- [机读阶段决定](../../reports/tabpfn35_native_recovery2_20261028/stage_decision.json)，逐动作证据位于reports/tabpfn35_native_recovery2_20261028/actions/。

第十二轮仍为CLOSED_FAILED_IMPLEMENTATION；五臂KB比较及其未决成本保持原结论。此处仅为当前同表数据的代理回归开发，不是100新种子确认，不评估新序列或真实实验收益。
