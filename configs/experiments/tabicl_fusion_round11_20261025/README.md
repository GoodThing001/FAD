# 第十一轮固定互补融合方案

状态：`FROZEN_FOR_REVIEW_NO_FORMAL_RUN`。本目录保存可审阅定义；三个阶段规格均 `runnable=false`，不包含可由现有 runner 启动的 `entrypoint`。

- 中文方案：`docs/项目记录/第十一轮TabICL与树模型互补融合冻结方案_20261025.md`。
- `frozen_plan.json`：两个候选、主要比较、指标、门槛、成本及停止规则。
- `members.json` / `environment_lock.json`：完整继承第十轮的四个成员与环境。
- `recipes.csv`：成员、原融合及两个候选的明确系数。
- `seed_manifest.json`：30 随机、30 分组与条件 100 确认预留，以及既有配置占用核对。
- `resource_budget.json`：物理拟合、含计时/审计的预测调用和硬资源上限。
- `development_random.json`、`development_motif.json`：各 210 个输出的不可执行规格。
- `conditional_confirmation_random.json`：只预留最多一个固定候选、600 个输出；仍需单独授权。

两个主要比较为 F_TX−TabICL 和 F_T3−TabICL，统一 97.5% 校正配对区间。开发完整验收、各项门槛通过且随机均值 ≥0.60 才报告确认资格。

当前只做静态方案验收，见 `reports/tabicl_fusion_round11_20261025/planning_acceptance.json`；没有模型加载、拟合、前向或远端作业。
