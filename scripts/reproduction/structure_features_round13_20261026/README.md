# 第十三轮独立实现准备

状态：`DRAFT_FOR_REVIEW_NO_RUN`。没有可执行的正式提取、训练或 `run_experiment.py` 配置。

| 文件 | 已准备内容 | 尚未完成的验证 |
|---|---|---|
| `readouts.py` | 两词表、151-token 坐标、78 掩码计划、25-token log-softmax、66 列 MLI/ERNIE 读出、原始配对先验、P12 拼接 | 真实官方 checkpoint 数值、批量不变性 |
| `extraction_contracts.py` | 向明确提供的冻结 backend 传递输入，计数逻辑输入与 batch 调用 | torch/fairseq backend 的实际载入、设备与数值兼容 |
| `tabicl_bridge.py` | 引用未改动的固定 Runtime、Recorder、fitted_state 和既有评价接口 | 114 列在固定八视图下的模型与训练内统计验收 |
| `test_contracts.py` | 仅使用合成数组验证坐标、符号、对称化、维度 | 不覆盖任何真实编码器或 TabICL 模型 |

## 复用范围

- [第十轮 Runtime / Recorder / fitted_state](../tabicl_round10_20261025/model.py)：参数、权重、版本及八视图原样保留。输入矩阵从 48 变成 114 列是本轮实验因素，不替换其预处理器。
- [既有 metrics / outer_split](../rnafm_round9_20261025/common.py)：使用新保留种子，未来所有流程共享一次生成并保存的精确索引；本次未调用划分器。
- [固定树模型工厂](../refresh_benchmark_20261021.py)与[原序列特征装配](../refresh_features_20261021.py)：仅为同划分固定 XGB、原融合及其成员参照，不重开传统特征搜索。
- 第十、十一轮已接受的旧宽度成员检查可复用；本轮必须新增 114 列、两编码器、掩码与 raw attention 语义的检查，不能借旧 PASS 声称新流程已验收。

本轮没有修改旧 benchmark、固定适配器或入口。将来需要授权、完成有界可行性并正式冻结成本上限后，才另建执行配置接入 `scripts/run_experiment.py`。不得将本目录的数组检查结果当作正式实验完成记录。
