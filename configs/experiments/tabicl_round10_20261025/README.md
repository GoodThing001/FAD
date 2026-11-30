# 第十轮 TabICLv2 冻结配置

状态：`FROZEN_FOR_REVIEW_NO_FORMAL_RUN`。本目录是可审阅规格，不授权或启动正式开发。

- [中文方案](../../../docs/项目记录/第十轮TabICLv2回归冻结方案_20261025.md)
- [完整机读方案](frozen_plan.json)
- [官方固定模型接口配置](model_config.json)
- [源码与唯一公开回归权重](source_lock.json)
- [实际可用环境](environment_lock.json)
- [种子清单与占用检查](seed_manifest.json)
- [配方表](recipes.csv)
- [随机开发预留规格](development_random.json)
- [片段分组开发预留规格](development_motif.json)
- [条件确认预留规格](conditional_confirmation_random.json)

唯一新流程为固定八视图的 TabICLv2＋P12；C12 不纳入。阶段规格均为 `runnable=false`，正式入口将在后续授权实施时通过 `scripts/run_experiment.py` 创建。

[可行性验收](../../../reports/tabicl_round10_20261025/preflight/planning_acceptance.json)和[合成标签检查](../../../reports/tabicl_round10_20261025/preflight/forward_check.json)已完成。真实 gbsa 未用于试跑评分，原环境未升级。
