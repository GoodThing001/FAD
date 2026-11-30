# 固定TabICL标签量与覆盖学习曲线

状态：FROZEN_AUTHORIZED_EXECUTION。复用第十六轮60份精确外层索引，五档嵌套训练量，最多306上下文与306预测、2448视图。

`frozen_plan.json`固定全部身份、采样、预算与停止规则；`shared_outer_splits.json`是既有索引的逐项副本，不重新划分。FULL按新嵌套排列重新建立，未复用不同顺序的原输出。`execution.json`通过scripts/run_experiment.py执行。
