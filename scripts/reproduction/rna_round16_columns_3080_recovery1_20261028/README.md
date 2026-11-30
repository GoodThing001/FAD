# 3080逐列批记录层续跑

复用原固定数值流程，仅对Windows的JSON进度文件替换增加有界等待：`Path.replace`遇到`PermissionError/WinError 5`时依次等待0.01、0.02、0.04、0.08、0.16、0.32、0.64秒；持续占用仍抛出异常。模型调用不重试。

`prepare.py`执行零模型记录层检查及已审计结果接收。`background_worker.py`跳过18个已完成种子和两个部分种子的有效单位，未完成单位沿用原数值流程。`background_driver.py`继承原账目和绝对截止时间，通过`launch.py`接入`scripts/run_experiment.py`。`pipeline.py`保留隐藏长进程的日志。

来源：`reports/rna_round16_columns_3080_20261027/background/`。新输出：`reports/rna_round16_columns_3080_recovery1_20261028/`。结果复用接收记录为`reuse_admission.json`；最终完整性、逐种子数组审计、统计汇总及累计账目决定完成状态。
