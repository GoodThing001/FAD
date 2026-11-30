# B正式执行配置

冻结入口：[frozen_plan.json](frozen_plan.json)。用户已授权B全表提取、30随机＋30第一片段分组开发、预定计时与独立审计。A/MLI、确认、算法与监控均不授权。

各阶段配置通过scripts/run_experiment.py执行，run前缀`ernie_round13_B_20261026_`。调用合计不超过6426个ERNIE输入、264个TabICL上下文、288次predict/2304视图、180次固定树拟合。计时使用已有拟合状态，不能额外fit。各步骤失败不重试。
