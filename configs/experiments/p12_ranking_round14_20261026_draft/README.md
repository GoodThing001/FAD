# 第十四轮 P12 排序目标适配配置草案

状态：`DRAFT_FOR_REVIEW_NO_RUN`。

| 文件 | 内容 |
|---|---|
| [draft_plan.json](draft_plan.json) | 数据身份、唯一架构、M/R训练、四组设置、保留种子、比较族、门槛和调用账 |
| [seed_reservation_review.json](seed_reservation_review.json) | 本地458份配置/冻结记录的静态种子占用核对；未生成划分 |
| [proposed_synthetic_feasibility.json](proposed_synthetic_feasibility.json) | 待讨论的有界合成模型可行性测量；当前未授权执行 |
| [formula_review.json](formula_review.json) | 本次纯合成NumPy数组检查，不是模型或实验验收 |
| [source_review.json](source_review.json) | 论文、官方实现与项目复用边界 |

中文方法见[方案](../../../docs/项目记录/第十四轮P12排序目标适配方案_20261026.md)，源码见[实现草案](../../../scripts/reproduction/p12_ranking_round14_20261026/README.md)。

本目录不是可直接运行的实验配置：没有runner命令、输出run或DONE/PASS声明。开发、技术可行性模型调用、100种子确认均未授权。正式墙钟/内存上限尚待合成测量及审阅；调用数是拟议边界，不是启动许可。

拟保留随机151001–151030、第一片段分组153001–153030；条件确认155001–155100只作预留。核对范围是当前本地记录，不含远端；未来启动前重新核对占用。本次没有调用划分生成函数。
