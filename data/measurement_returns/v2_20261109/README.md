# v2真实计算结果归档

接收日期：2026-11-09。状态：STAGED_AWAITING_EXPERIMENT_APPROVAL。

来源为用户提供的待测数据.xlsx。1000条序列与冻结v2名单逐条对应，无遗漏、重复或旧数据交集；全部149nt且137位固定骨架一致。MMGBSA和Docking值均为有限数值。LEN列的1000个LEN公式及其缓存均与序列实际长度149一致。

| 路径 | 内容 | 访问用途 |
|---|---|---|
| nonR/returned_900.csv | 新增900条非R的标准五列表 | 正式接收前的训练候选 |
| identity_map.csv | 原Excel行、源文件标记、冻结candidate_id、完整序列及R身份 | 身份追溯，无真实数值 |
| sealed_R/returned_100.csv | 独立外测100条的标准五列表 | 仅封存，禁止训练和提前统计 |
| restricted_source/待测数据.xlsx | 原始返回文件的逐字节副本，包含全部1000条真值 | 来源保存；按R封存材料处理 |
| manifest.json | 来源、字段映射、核对结果、用户确认及接收状态 | 普通回执 |

源字段r_psp_MMGBSA_dG_Bind映射为目标gbsa；r_i_docking_score映射为dock，不能作为代理模型输入。标准表格式与旧dataset.csv一致：candidate_id、Sequence、gbsa、dock、length。

用户已于2026-11-09确认沿用旧数据的计算流程、单位和汇总口径。未提供单独测量QC报告、计算种子和逐构象记录，未补造这些字段。数据整理已完成，正式协议登记与专用receive尚未执行，原批次PENDING_PROTOCOL/PARKED状态保持不变。

独立CPU审计见../../../evidence/measurement_return_v2_20261109/independent_audit.json（项目根目录下的evidence目录）。审计仅在进程内比较R数值是否逐单元格一致，没有发布R值、分布或发现统计。

拟用于后续实验的合并表为../../prepared/fad_2904_v2_20261109/dataset.csv，包含原2004条及新增900条，排除全部R100。该表尚未启用。

## 当前使用状态：2026-11-09

以上为数据准备阶段记录。获批的30种子验证及三组R100外测现已完成，v2结果已正式接收，R100在全部预测冻结后揭示一次并继续排除训练。当前优先推荐2904条B方案；379条补充单独保留。最新状态见项目data/current_research_state.json，结果见reports/real_label_gain_20261109/真实新增数据预测增益_结果报告.md。
