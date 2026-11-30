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

![发现曲线](../../reports/tabpfn35_vs_tabicl_greedy_20261029/discovery_curves.png)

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

![原生精度曲线](../../reports/tabpfn35_vs_tabicl_greedy_20261029/native_holdout_curves.png)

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

![逐种子完整成本比](../../reports/tabpfn35_vs_tabicl_greedy_20261029/cold_cost_ratios.png)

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

- [discovery_curve.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/discovery_curve.csv)
- [final_discovery.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/final_discovery.csv)
- [native_holdout_curve.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/native_holdout_curve.csv)
- [final_cross_evaluation_2x2.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/final_cross_evaluation_2x2.csv)
- [paired_per_seed.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/paired_per_seed.csv)
- [primary_comparison.json](../../reports/tabpfn35_vs_tabicl_greedy_20261029/primary_comparison.json)
- [cold_replay_costs_per_seed_arm.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/cold_replay_costs_per_seed_arm.csv)
- [physical_action_costs.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/physical_action_costs.csv)
- [component_costs.csv](../../reports/tabpfn35_vs_tabicl_greedy_20261029/component_costs.csv)
- [cost_totals.json](../../reports/tabpfn35_vs_tabicl_greedy_20261029/cost_totals.json)
- [independent_array_audit.json](../../reports/tabpfn35_vs_tabicl_greedy_20261029/independent_array_audit.json)
- [independent_repeats.json](../../reports/tabpfn35_vs_tabicl_greedy_20261029/independent_repeats.json)
- [call_ledger.json](../../reports/tabpfn35_vs_tabicl_greedy_20261029/call_ledger.json)
- [stage_decision.json](../../reports/tabpfn35_vs_tabicl_greedy_20261029/stage_decision.json)
