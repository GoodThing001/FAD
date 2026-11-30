# TabICLv2 第十轮开发入口

冻结方案原件位于 `configs/experiments/tabicl_round10_20261025/`。可执行配置位于独立的 `configs/experiments/tabicl_round10_20261025_execution/`，只包含随机开发、片段分组开发和六个预定种子的审计复跑。

`benchmark.py` 对每个外层训练部分建立独立的固定权重上下文。八个视图使用同一个公开回归权重，输出反变换后的等权均值。`model.py` 只记录官方调用实际计算的视图，不另算视图或改变推理。固定三成员各拟合一次，保存模型供无重训的预测审计，并构成原等权秩融合。

运行顺序为随机开发、片段分组开发、六种子复跑、独立 CPU 审计及报告。三个模型运行均通过 `scripts/run_experiment.py` 的开发配置执行；审计工具为 `tools/audit_tabicl_round10_20261025.py`，汇总工具为 `tools/analyze_tabicl_round10_20261025.py`，汇总独立复核为 `tools/audit_tabicl_round10_summary_20261025.py`。

本入口不提供确认训练、参数搜索、微调、视图筛选或新融合权重。运行包保存精确划分、原始测试真值、逐候选预测、八视图、训练内变换状态、固定成员模型及逐单元资源账。
