# ERNIE 路线 B 技术测量源码

状态：COMPLETE_BOUNDED_TECHNICAL_FEASIBILITY。结果见[报告](../../../docs/项目记录/第十三轮ERNIE路线B技术可行性结果_20261026.md)。

| 文件 | 作用 |
|---|---|
| fix_inputs.py | 固定四条合成序列与本次预算元数据 |
| prepare_assets.py | 独立venv、固定官方源码及通用权重准备；保留网络失败记录 |
| asset_inventory.py | 只读记录实际环境与官方资产身份，无模型调用 |
| measure.py | runner入口；ERNIE与TabICL分阶段顺序运行，共享900秒墙钟账本，调用前记账 |
| audit_arrays.py | 独立读取保存数组复核66列、重复、反变换及训练统计，不加载模型 |
| summarize.py | 汇总实测组件及有依据的线性成本估算 |

复用原纯数组读出及原TabICL Runtime/Recorder/fitted_state。没有修改官方前向语义或冻结TabICL环境。已完成12次ERNIE前向、2个TabICL上下文及6次八视图预测，不能重新执行或静默重试。
