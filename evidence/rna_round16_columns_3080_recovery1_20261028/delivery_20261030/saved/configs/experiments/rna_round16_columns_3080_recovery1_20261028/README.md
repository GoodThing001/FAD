# 3080逐列批续跑执行配置

`plan.json`、`background_frozen.json`保留原科学配置，只更新独立输出身份。`recovery_limits.json`记录原始时钟、未退款的累计调用及结果接收边界。`reuse_expectations.csv`对应95,451份已审计有效输出。

新run：`rna_round16_columns_3080_recovery1_20261028_background`。

通过`scripts/run_experiment.py`运行`execution.json`。原绝对截止北京时间2026-11-05 23:59:16.143703不变；上下文与预测尝试各最多299,700次，视图最多2,397,600次。原失败尝试和同输入复用计数继承，不归零。

完整目标仍为60外层、299,700输出。当前接收的结果不等于全批完成；原始第十六轮全矩阵的AF和完整背景组删除不属于本次续跑范围。
