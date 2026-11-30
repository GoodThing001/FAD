# TabPFN‑C12与TabICL动态贪心：同预算有限池比较

状态：**COMPLETE_NO_PROMOTION**。30个配对种子、每臂200条初始标签与五批100次新增查询全部完成。C相对T的最终新增发现regret平均收益为0.076311，95%配对区间[-0.075705, 0.282996]，中位数0.000000；胜/平/负为3/22/5。

C未同时达到本轮预定有限继续条件，保留现有T。本批不替换正式主线，不启动确认。

## 发现效果

| arm | mean_regret | median_regret | missed_fraction | mean_recall |
| --- | --- | --- | --- | --- |
| C | 0.461749 | 0.087031 | 0.633333 | 0.265012 |
| T | 0.538060 | 0.087031 | 0.533333 | 0.266194 |

| arm | queried | discovery_regret | pool_top10_recall | cumulative_best_gbsa | mean_nearest_hamming | within_batch_mean_hamming |
| --- | --- | --- | --- | --- | --- | --- |
| C | 20 | 2.854999 | 0.065721 | -68.567374 | 3.111667 | 6.068246 |
| C | 40 | 2.112890 | 0.114421 | -69.176286 | 2.888333 | 6.634912 |
| C | 60 | 0.992985 | 0.166194 | -70.077636 | 2.878333 | 6.829474 |
| C | 80 | 0.742682 | 0.217730 | -70.278856 | 2.813333 | 6.858070 |
| C | 100 | 0.461749 | 0.265012 | -70.535249 | 2.818333 | 6.894035 |
| T | 20 | 2.992800 | 0.064775 | -68.527232 | 3.075000 | 6.216140 |
| T | 40 | 2.011886 | 0.120804 | -69.235294 | 2.908333 | 6.669474 |
| T | 60 | 1.075714 | 0.173050 | -69.994906 | 2.835000 | 6.550877 |
| T | 80 | 0.716074 | 0.221749 | -70.330006 | 2.816667 | 6.816316 |
| T | 100 | 0.538060 | 0.266194 | -70.483479 | 2.758333 | 7.031930 |

![发现曲线](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/discovery_curves.png)

regret只计算新增查询的最小真实gbsa减固定1403条P0最小值，初始200条不计入该终点。累计最好值另含初始已知。P0顶部集合固定141条，真值精确并列按candidate_id；未命中最优者标为预算内未达到，不把100次写成达标查询次数。

## 唯一主要比较与预定门槛

| paired_seeds | mean_benefit | median_benefit | CI95_lower | CI95_upper | wins | ties | losses | largest6_positive_share_of_positive_sum | largest6_positive_share_of_net_sum | pool_top10_recall_delta | common_T_holdout_spearman_delta | common_C_holdout_spearman_delta | median_per_seed_C_over_T_full_cold_cost_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 0.076311 | 0.000000 | -0.075705 | 0.282996 | 3 | 22 | 5 | 1.000000 | 1.670473 | -0.001182 | -0.001103 | -0.003428 | 3.074236 |

| gate | passed |
| --- | --- |
| mean_regret_benefit_at_least_010 | False |
| paired95_CI_lower_positive | False |
| pool_recall_noninferiority | True |
| common_T_precision_noninferiority | True |
| median_full_cold_cost_ratio_at_most5 | True |
| time_caps | True |

10000次bootstrap按完整配对种子重采样，采用唯一主要比较的95%双侧区间。0.10个原表单位及5倍成本上限均在评分前冻结，没有沿用旧K的0.5门槛或原生回归比较的50倍上限。最大六个正收益分别占全部正收益与净收益的比例分列；净收益非正时后者缺失。

## 原生精度曲线与最终2×2评价

| arm | known_rows | spearman | top10_recall | best10_regret | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| C | 200 | 0.399018 | 0.324390 | 2.755043 | 4.300606 | 5.518415 |
| C | 220 | 0.395685 | 0.322764 | 2.279196 | 4.306883 | 5.527800 |
| C | 240 | 0.400070 | 0.320325 | 1.893793 | 4.303434 | 5.517601 |
| C | 260 | 0.407401 | 0.321951 | 1.334288 | 4.288931 | 5.497622 |
| C | 280 | 0.412261 | 0.314634 | 1.581628 | 4.275353 | 5.485677 |
| C | 300 | 0.416434 | 0.323577 | 1.341473 | 4.266672 | 5.471061 |
| T | 200 | 0.395510 | 0.317073 | 3.106911 | 4.333826 | 5.541162 |
| T | 220 | 0.398954 | 0.317886 | 2.531992 | 4.329731 | 5.534466 |
| T | 240 | 0.405786 | 0.329268 | 1.918163 | 4.311754 | 5.510912 |
| T | 260 | 0.413667 | 0.328455 | 1.868406 | 4.284718 | 5.484597 |
| T | 280 | 0.419237 | 0.334146 | 1.676719 | 4.264991 | 5.465610 |
| T | 300 | 0.424158 | 0.331707 | 1.372902 | 4.244673 | 5.448856 |

![原生精度曲线](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/native_holdout_curves.png)

| selected_by | evaluator | spearman | top10_recall | best10_regret | MAE | RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| C | C | 0.416434 | 0.323577 | 1.341473 | 4.266672 | 5.471061 |
| C | T | 0.423055 | 0.329268 | 1.185377 | 4.249851 | 5.452219 |
| T | C | 0.419862 | 0.329268 | 1.520534 | 4.259467 | 5.465236 |
| T | T | 0.424158 | 0.331707 | 1.372902 | 4.244673 | 5.448856 |

行selected_by为选出300条标签的臂，列evaluator为共同固定评价器。两个对角结果来自各自300标签状态的已保存预测，两个非对角各另建上下文。原生曲线含模型与选中标签的共同影响；相同T评价器的数据收益为-0.001103，不能把跨模型对角差全部归因于选样。

## 完整冷回放成本

逐种子先计算C/T完整冷回放比，再取中位数：3.074236。每个臂从新控制器进程启动，经读取与编码、6个独立冷模型worker、5次整批提交/揭示、6次原生holdout预测、记录及退出完整计时；OS文件缓存未清除。交叉评价单列为研究诊断费用，未混入某臂选样成本。3个完整配对复跑兼作冷回放测量，未新增冷模型调用。

| stage | role | physical_contexts | predict_attempts | charged_views | summed_serial_worker_wall_seconds | summed_worker_CPU_seconds |
| --- | --- | --- | --- | --- | --- | --- |
| synthetic | native_trajectory | 4 | 10 | 80 | 132.546766 | 130.829948 |
| main | native_trajectory | 360 | 660 | 5280 | 9199.830784 | 8999.902528 |
| main | cross_evaluation | 60 | 60 | 480 | 1082.979849 | 1049.370364 |
| repeat | native_trajectory | 36 | 66 | 528 | 888.594523 | 867.031593 |
| repeat | cross_evaluation | 6 | 6 | 48 | 101.180334 | 97.177234 |

![逐种子完整成本比](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/cold_cost_ratios.png)

## 固定身份、隔离和审计

唯一数据fad_latest_20261021：2004条唯一149nt、独立gbsa最小化；位点115–119/133–139。新种子191001–191030，每种子共享200初始/1403池/401隔离holdout。T为固定TabICLv2＋48列P12，C为TabPFN‑3.5 Base＋12列C12；固定9.0.0、官方提交c70b6ef0488858d32244c52222abfc0c5be207d6和仓库revision06bf2ba35c80a92a3b9abb436b99cf49e7a0365e的同一通用权重，均为8视图FP32与原生均值，无梯度更新。

原冻结Linux环境CPU验证与五批提交/揭示fixture先通过，模型调用为0。合成动态预检为4上下文、10预测、80视图，覆盖初始未见类别及200→220标签后的字典重建。合法未知类别可由原生步骤表示为NaN；最终预测必须有限，训练前缀、目标尺度、类别字典与CPU/GPU统计隔离必须通过。单条/批量差异仅测量，不用于调参。

选择器仅接收均值和候选ID，worker请求只含当前已知标签及无标签查询特征；先保存20个完整提交ID，再由oracle返回该批真值，不保留占位。6个真实已知状态均新建上下文，包括末批300标签。holdout评价不回传选择器。独立复算仅读保存记录，重建排序、查询/返回、类别尺度、8视图原生均值/分布聚合、发现和预测曲线及成本；三配对种子完整复跑按atol=rtol=1e−5核对预测，完整查询ID须一致。

## 调用和计量范围

| item | actual |
| --- | --- |
| contexts_attempted | 466.000000 |
| contexts_returned | 466.000000 |
| contexts_completed | 466.000000 |
| predicts_attempted | 802.000000 |
| predicts_returned | 802.000000 |
| predicts_completed | 802.000000 |
| logical_views_charged | 6416.000000 |
| logical_views_returned | 6416.000000 |
| logical_views_completed | 6416.000000 |
| GPU_seconds | 11405.132256 |

规范有效矩阵466上下文/802预测/6416视图，累计硬上限468/810/6480。仅两个合成技术worker可在CPU复现并验证后替换；余额不能用于正式失败重跑。实际失败消耗保留，未要求用满上限。

模型进程串行累计完整墙钟11405.132256秒，完整模型worker CPU 11144.311667秒。父级冷臂进程包含模型worker，不能与子级墙钟/CPU相加。构造/加载、fit、池预测、原生holdout、采集、提交、揭示、状态记录、交叉评价及复算分项保存；无法分离的独立组件保持null。原任务起点与24小时模型、36小时执行时限固定，不重置。最终runner完整生命周期CPU另由外层wait4记录。

## 适用边界与材料

这些是同一2004条表的重复划分和虚拟揭示，不是独立外部验证或新增GBSA。主比较6000次虚拟揭示不是6000条新增独立测量；没有真实单次GBSA计时，未报告计算金额、小时或真实测量次数的节省。既有TabPFN原生回归、KB及第十二轮终态保持不变；0.60确认入口没有因离线发现结果改变。完成后停止，不启动真实计算、KB、微调、新搜索、100种子确认或监控。

- [discovery_curve.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/discovery_curve.csv)
- [final_discovery.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/final_discovery.csv)
- [native_holdout_curve.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/native_holdout_curve.csv)
- [final_cross_evaluation_2x2.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/final_cross_evaluation_2x2.csv)
- [paired_per_seed.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/paired_per_seed.csv)
- [primary_comparison.json](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/primary_comparison.json)
- [cold_replay_costs_per_seed_arm.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/cold_replay_costs_per_seed_arm.csv)
- [physical_action_costs.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/physical_action_costs.csv)
- [component_costs.csv](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/component_costs.csv)
- [cost_totals.json](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/cost_totals.json)
- [independent_array_audit.json](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/independent_array_audit.json)
- [independent_repeats.json](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/independent_repeats.json)
- [call_ledger.json](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/call_ledger.json)
- [stage_decision.json](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/stage_decision.json)


## 发现速度、覆盖与完整回放实测

| arm | hit_fraction_by100 | missed_fraction_by100 | median_first_hit_batch_conditional_on_hit | hit_count | hit_count_by_batch1 | hit_count_by_batch2 | hit_count_by_batch3 | hit_count_by_batch4 | hit_count_by_batch5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T | 0.466667 | 0.533333 | 3.000000 | 14 | 2 | 6 | 8 | 12 | 14 |
| C | 0.366667 | 0.633333 | 2.000000 | 11 | 3 | 6 | 7 | 9 | 11 |

命中时间仅在实际命中者中描述；未命中保持预算内未达到。按批累计命中数同时保留，避免将条件中位数误读为全体种子的达标时间。

| arm | queried | mean_nearest_hamming | within_batch_mean_hamming | within_batch_min_hamming | new_first_fragment | cumulative_first_fragment_gain | new_second_fragment | cumulative_second_fragment_gain | new_fragment_combinations | cumulative_fragment_combinations_gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C | 20 | 3.111667 | 6.068246 | 2.000000 | 0.000000 | 0.000000 | 19.833333 | 19.833333 | 20.000000 | 20.000000 |
| C | 40 | 2.888333 | 6.634912 | 1.900000 | 0.000000 | 0.000000 | 19.866667 | 39.700000 | 20.000000 | 40.000000 |
| C | 60 | 2.878333 | 6.829474 | 1.833333 | 0.000000 | 0.000000 | 19.700000 | 59.400000 | 20.000000 | 60.000000 |
| C | 80 | 2.813333 | 6.858070 | 1.966667 | 0.000000 | 0.000000 | 19.733333 | 79.133333 | 20.000000 | 80.000000 |
| C | 100 | 2.818333 | 6.894035 | 1.866667 | 0.166667 | 0.166667 | 19.566667 | 98.700000 | 20.000000 | 100.000000 |
| T | 20 | 3.075000 | 6.216140 | 2.000000 | 0.000000 | 0.000000 | 19.866667 | 19.866667 | 20.000000 | 20.000000 |
| T | 40 | 2.908333 | 6.669474 | 1.966667 | 0.000000 | 0.000000 | 19.766667 | 39.633333 | 20.000000 | 40.000000 |
| T | 60 | 2.835000 | 6.550877 | 1.900000 | 0.000000 | 0.000000 | 19.733333 | 59.366667 | 20.000000 | 60.000000 |
| T | 80 | 2.816667 | 6.816316 | 2.033333 | 0.033333 | 0.033333 | 19.800000 | 79.166667 | 20.000000 | 80.000000 |
| T | 100 | 2.758333 | 7.031930 | 1.900000 | 0.033333 | 0.066667 | 19.566667 | 98.733333 | 20.000000 | 100.000000 |

| stage | arm | episodes | mean_seconds | median_seconds | minimum_seconds | maximum_seconds | full_CPU_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | C | 30 | 236.040994 | 233.221644 | 210.726374 | 268.282991 | 7573.290036 |
| main | T | 30 | 76.150294 | 74.672880 | 63.245519 | 90.129561 | 2367.304880 |
| repeat | C | 3 | 230.715422 | 229.017053 | 226.332095 | 236.797118 | 737.396312 |
| repeat | T | 3 | 70.509410 | 70.997444 | 69.190880 | 71.339905 | 218.367764 |

冷复跑使用191001、191015、191030三个预定完整配对种子，包含两臂六状态与最终两个非对角评价。逐臂冷费用为各自完整研究回放实现，包含原生holdout评价；交叉评价及控制器差额另见cross_evaluation_and_controller_costs.csv，差额项是派生量。

## 完整生命周期、资源与回收范围

| stage | wall_seconds | CPU_seconds | hierarchy_and_scope |
| --- | --- | --- | --- |
| whole experiment runner | 12102.760914 | 12800.644821 | parent: all model workers, arm/episode controllers and remote analysis; do not add nested rows |
| all serial model workers | 11405.132256 | 11144.311667 | nested in runner; nonoverlapping workers; physical model-stage budget |
| remote saved-array audit and analysis | 454.954264 | 454.681843 | nested in runner; analysis self CPU |
| original-environment CPU verification | 15.317112 | 15.292884 | separate before runner; module body timing; process startup not independently measured |
| postprocess and archive pipeline | 981.478914 | 991.105208 | separate after runner; CPU components below; tar and gzip overlap in wall time |
| canonical provenance and prediction projection | 14.973538 | 14.966256 | nested in export pipeline; self CPU |
| tar | 缺失 | 10.595430 | nested in archive pipeline; independent wall not measured |
| gzip | 缺失 | 963.648296 | nested in archive pipeline; independent wall not measured |
| archive transfer | 542.595797 | 126.921875 | separate network transfer; local process self CPU measured |
| local scoped extraction | 52.446859 | 46.093750 | separate after transfer |
| local independent saved-array review | 12.480477 | 9.906250 | separate after extraction; no model calls |
| pre-start evidence reading | 缺失 | 缺失 | duration unavailable; preserved as missing |

运行硬件：{'name': 'NVIDIA GeForce RTX 5090', 'uuid': 'GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2', 'physical_GPU_index': 1, 'free_GiB_at_admission': 20.1259765625, 'utilization_at_admission': 2.0, 'admitted_unix': 1793244257.1019983}。

| item | value |
| --- | --- |
| NVML_model_process_peak_GiB_sampled | 2.052734 |
| model_process_tree_RSS_peak_GiB_sampled | 2.873585 |
| Torch_peak_allocated_GiB | 1.186992 |
| Torch_peak_reserved_GiB | 1.458984 |
| GPU_process_limit_GiB | 28.000000 |
| model_process_tree_RSS_limit_GiB | 24.000000 |
| CPU_auxiliary_threads_limit | 2.000000 |
| model_processes_concurrent | 1.000000 |

NVML和进程树约每秒采样，Torch另报分配器峰值；两者口径分别保留。父级runner、逐臂控制器及模型worker彼此包含，费用不能相加。tar与gzip流水并行，只有完整流水墙钟可用；组件CPU可分别列出。原环境CPU预检进程启动、独立状态写入和输出保存等未分离计时保持缺失，相关动作已包含在相应实测父级范围。

完整原始记录归档已回收到C:/Users/mmc/.codex/visualizations/2026/10/21/01a15c07-d5f9-7d43-aadb-cb836c379edb/research_archives/tabpfn35_vs_tabicl_greedy_20261029/tabpfn35_vs_tabicl_greedy_20261029_delivery.tar.gz，工作区evidence/tabpfn35_vs_tabicl_greedy_20261029/delivery/保留回收与范围清单；原生概率/对数概率及状态数组全部保留在归档；本地工作目录解出无损字段子集，供轨迹、八视图均值、指标、配对区间和成本复算。逐桶概率/分布聚合由远端保存数组审计通过；本地未将未展开的概率矩阵冒称重新计算。投影来源逐项列在prediction_projection_manifest.json。

本地独立复算通过：466个上下文、802份预测投影、30个主配对种子和3个完整配对复跑，新增模型调用0。主表300行、最终60臂、原生holdout曲线360单元、最终2×2表120单元齐全。完整原始归档与本地投影的范围分别记录，历史失败包和旧任务账保持原路径。

- [完整生命周期成本](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/delivery_lifecycle_cost_scopes.csv)
- [发现速度](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/first_optimal_hit_summary.csv)
- [覆盖和距离](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/coverage_distance_summary.csv)
- [完整冷回放汇总](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/cold_replay_cost_summary.csv)
- [交叉评价与控制器费用](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/delivery_review/cross_evaluation_and_controller_costs.csv)
- [本地独立复算](../../../../evidence/tabpfn35_vs_tabicl_greedy_20261029/delivery/local_array_review/COMPLETE.json)


## 三个结论的对应关系

最终新增发现regret均值：T为0.538060，C为0.461749；冻结门槛及配对区间决定本轮是否获得同预算发现收益。100次新增查询内命中P0最优的种子数，T为14/30，C为11/30；逐批累计命中数用于描述发现速度，未命中者保持删失身份。

最终原生holdout Spearman：T为0.424158，C为0.416434。共同T评价器下，C选中标签相对T选中标签的平均差为-0.001103；共同C评价器下为-0.003428。原生对角精度、共同评价器的数据价值和新增发现regret分别回答不同问题，各自按保存结果解释。

最终holdout Spearman的2×2均值表：行为300条标签的选样臂，列为固定评价模型。

| selected_by | T | C |
| --- | --- | --- |
| T | 0.424158 | 0.419862 |
| C | 0.423055 | 0.416434 |

C的预算内命中率没有提高，本批不支持其更稳定命中池最优。发现速度同时参照逐批累计命中数，不从仅命中者的条件时间推出全体更早命中。

保存的八视图均值与原生输出的最大绝对重构差为7.247924805e-05，全部满足冻结的atol=rtol=1e−5判据；三个完整复跑的对应预测最大差均为0，查询轨迹完全一致。


正收益种子数为3；取最多六个正收益种子时，本批实际包含3个。其正收益之和占全部正收益的100.00%。该和占净收益的167.05%，净收益已扣除负收益种子的抵消。

| seed | T_discovery_regret | C_discovery_regret | regret_benefit_T_minus_C |
| --- | --- | --- | --- |
| 191020 | 2.549680 | 0.087031 | 2.462649 |
| 191008 | 0.823258 | 0.000000 | 0.823258 |
| 191006 | 3.000990 | 2.462649 | 0.538341 |


[逐种子、逐臂、逐批连续费用](../../../../reports/tabpfn35_vs_tabicl_greedy_20261029/per_seed_arm_batch_costs.csv)由完整父级起止和已保存揭示时间戳重构，六个连续区间覆盖各臂完整回放。首区间含启动及初始200标签上下文，末区间含第五批返回后的300标签上下文、最终原生holdout评价、记录及退出；各区间内模型worker费用另列且不重复相加。逐区间完整CPU未单独计时，保持缺失；完整逐臂CPU与每个worker CPU分别有实测记录。
