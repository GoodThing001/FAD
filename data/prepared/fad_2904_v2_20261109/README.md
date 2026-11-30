# 2904条训练准备集

状态：INACTIVE_AWAITING_EXPERIMENT_APPROVAL。

dataset.csv按原dataset.csv五列格式保存，前2004条逐字段保留原活动数据，后900条来自本批非R返回；共2904条唯一149nt序列。所有R100均排除。

该表用于准备新旧代理模型比较，当前active_dataset.json仍指向原2004条。正式接收、模型实验及R揭示均需按获批方案执行。

来源与确认信息见../../measurement_returns/v2_20261109/manifest.json。Docking列仅保留原始测量数据，不作为P12输入。

## 当前使用状态：2026-11-09

以上为数据准备阶段记录。获批的30种子验证及三组R100外测现已完成，v2结果已正式接收，R100在全部预测冻结后揭示一次并继续排除训练。当前优先推荐2904条B方案；379条补充单独保留。最新状态见项目data/current_research_state.json，结果见reports/real_label_gain_20261109/真实新增数据预测增益_结果报告.md。
