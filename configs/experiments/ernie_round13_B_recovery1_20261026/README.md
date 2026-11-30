# B正式执行配置

本目录是授权的最小修复续跑配置。继承 `ernie_round13_B_20261026` 的2004条PT输入及53.57919795601629秒累计编码器/模型墙钟，整批截止仍为北京时间15:19:21。科学配方和上限不变；原失败包保留。

`inherit.py` 在启动前核验并继承原共享划分、账本和读出证书；`driver.py` 跳过原prepare阶段，extract阶段只新增RND输入，PT缓存从原run复用。`prepare.json` 不在本次续跑驱动序列内。实际状态见 [续跑记录](../../../docs/项目记录/第十三轮ERNIE路线B最小修复续跑记录_20261026.md)。

冻结入口：[frozen_plan.json](frozen_plan.json)。用户已授权B全表提取、30随机＋30第一片段分组开发、预定计时与独立审计。A/MLI、确认、算法与监控均不授权。

各阶段配置通过scripts/run_experiment.py执行，run前缀`ernie_round13_B_recovery1_20261026_`。调用合计不超过6426个ERNIE输入、264个TabICL上下文、288次predict/2304视图、180次固定树拟合。计时使用已有拟合状态，不能额外fit。各步骤失败不重试。
