# 第十六轮配置与资源记录

唯一活动数据：`fad_latest_20261021`。用户原执行指令保存在`authorized_instruction.txt`。

- `raw_structure.json`：2004条当前序列的共享完整NUPACK缓存。
- `assemble.json`、`assemble_final.json`：无标签特征装配。
- `limits.json`：初始独立技术额度，原生微调最多4次、每次最多3epoch。
- `technical.json`：初始四宽度技术测量。
- `canonical_width.json`：规范输入尺寸核对，消耗原剩余完整D上下文与预测额度。
- `resource_revision1.json`：用户明确授权两卡各1进程、每进程28GiB显存、主机合计48GiB、CPU辅助总数≤2。
- `limits_dual1_active.json`：继承原截止点及调用上限，不重置计时。
- `resource_revision1_execution.json`：28GiB资源修订执行。
- `resource_revision2_proposal.json`：官方内部张量分块参数提案；授权及执行状态另行记录。

正式矩阵的列、组、配方与调用数量见`reports/rna_feature_adaptation_round16_20261027/call_budget.json`和`recipes.csv`。正式阶段完整墙钟上限须在资源可行性与不同宽度成本验收后，按保守估计的2倍冻结；本配置目录尚未把未验收的资源路径标为正式完成。

随机种子预留171001–171030，第一片段分组种子预留173001–173030；配置静态检索未发现其他轮次占用。尚未生成真实外层划分或成绩。
