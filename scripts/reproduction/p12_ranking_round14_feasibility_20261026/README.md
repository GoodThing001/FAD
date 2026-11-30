# 第十四轮P12排序目标：有界合成技术测量

本目录保存独立执行层；原`p12_ranking_round14_20261026`草案保持原件。科学设置、四组正式参数和晋级规则未改变。本次只执行C0、4次合成拟合、12次恢复后预测、8次损失张量梯度检查。

| 文件 | 作用 |
|---|---|
| `measure.py` | 经`scripts/run_experiment.py`组织顺序调用、累计预算、进程树RSS与失败停止 |
| `worker.py` | 单独进程执行一次损失检查阶段、一次拟合或一次预测；FP32、确定性、训练Dropout保留 |
| `model.py`、`objectives.py` | 固定网络图与低分优先成对损失，取自原草案 |
| `training_draft.py` | 原草案训练参考及实际复用的纯记录选参函数；本次不执行其模型拟合入口 |
| `spec.py` | 原正式草案的参数与调用规模记录；本次只用C0 |
| `audit_saved.py` | NumPy独立复核、组件成本表、历史成本引用及外推；不导入torch或调用模型 |

结果见[技术报告](../../../docs/项目记录/第十四轮P12排序目标技术可行性结果_20261026.md)、[独立审计](../../../reports/p12_ranking_round14_feasibility_20261026/independent_audit.json)与[成本账](../../../reports/p12_ranking_round14_feasibility_20261026/cost_summary.json)。

已执行run为`p12_ranking_round14_feasibility_20261026`，完整包位于[evidence目录](../../../evidence/p12_ranking_round14_feasibility_20261026/runs/p12_ranking_round14_feasibility_20261026/)。4次拟合之后，预测均在新进程加载相应拟合状态，每次恰好一次网络前向；没有热身或追加推理。

本目录没有正式30随机＋30分组开发配置。可行性结果不代表真实gbsa收益，也不授予正式开发或确认资格。
