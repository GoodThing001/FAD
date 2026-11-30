# 3283条训练准备集

状态：INACTIVE_AWAITING_EXPERIMENT_APPROVAL。

dataset.csv按旧dataset.csv的五列格式保存，顺序为原2004条、v2新增非R900条、facs补充去重379条。共3283条唯一149nt序列，排除全部R100。

前2904条与../fad_2904_v2_20261109/dataset.csv逐字段相同；后379条来自../../measurement_returns/facs_supplement_20261109/new_unique_379.csv。补充来源没有Docking值，相应dock列为空。

拟用于三组固定模型比较中的C组；A组为原2004条，B组为2904条。实验待用户批准，当前活动数据仍为原2004条。

## 当前使用状态：2026-11-09

以上为数据准备阶段记录。获批的30种子验证及三组R100外测现已完成，v2结果已正式接收，R100在全部预测冻结后揭示一次并继续排除训练。当前优先推荐2904条B方案；379条补充单独保留。最新状态见项目data/current_research_state.json，结果见reports/real_label_gain_20261109/真实新增数据预测增益_结果报告.md。
