# ERNIE 路线 B 有界技术测量

本目录独立于原A/B可行性提案，只允许B_PT、B_RND和合成TabICL检查。实际完成结果见[技术报告](../../../docs/项目记录/第十三轮ERNIE路线B技术可行性结果_20261026.md)。

- `limits.json`：120分钟任务、900秒模型阶段和全部调用上限。
- `synthetic_inputs.json`：模型调用前固定的四条149nt合成序列及A/C/G/U/A/U顺序。
- `ernie.json`：通过scripts/run_experiment.py运行的ERNIE阶段配置。
- `tabicl.json`：在原固定环境运行的合成48/114列检查配置。

两个执行run均已完成，预算已用完。不得重跑这些配置或据此启动全表提取、正式开发、确认、MLI或监控。
