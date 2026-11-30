# 5265 条训练准备集（D0 + N + group5）

状态：**INACTIVE_PENDING_EVALUATION。** 已生成并通过身份核对，但未用于任何正式结果，也未改动活动数据指针。

- 组成：原 D0 2004 条 + v2 新增非R 900 条 + group5 新返回 2361 条 = **5265 条唯一 149nt 序列**，顺序与来源顺序一致。
- 列：`candidate_id, Sequence, gbsa, dock, length`，与既有 `dataset.csv` 相同。group5 行的 `dock` 为空（来源未提供 Docking Score），保持空值不填 0。
- 与 [fad_2904_v2_20261109](../fad_2904_v2_20261109/dataset.csv) 的关系：前 2904 行逐字段相同，其后追加 [new_unique_2361.csv](../../measurement_returns/group5_20261123/new_unique_2361.csv)。
- R100 已排除；S379 未包含（此前对照显示 S 无额外收益，需要时用 [fad_3283](../fad_3283_v2_facs_20261109/dataset.csv) 另行构造）。
- SHA256：`228D6F35A8E7A0791E888220E2CDA5EB2050406C5A3CE9DCF8B095239E4E390A`。
- 评估证据：[group5 新增数据评估](../../../docs/汇报/group5新增数据接收与新增收益评估_20261123.md)；当前结论见 `reports/group5_addition_20261123/`、`reports/group5_proxy_gain_20261123/`、`reports/group5_proxy_selective_20261123/`。
- 回写工具：[tools/organize_group5_return_20261123.py](../../../tools/organize_group5_return_20261123.py)。

> 该表是**准备阶段的合并视图**，不是活动数据入口。正式运行必须从 `data/active_dataset.json` 解析身份并对照 `registry.csv` 校验 SHA256。
