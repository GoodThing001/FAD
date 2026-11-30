# 3080逐列执行入口

`pipeline.py`通过项目runner依次运行技术检查与正式后台批；技术失败停止。`common.py`保持固定2.2.0权重、FP32、8视图及0.25分块；`freeze.py`依据实测吞吐固定有限调用和执行上限；`background_worker.py`逐单位事务提交SQLite；`audit.py`只复核保存数组；`summarize.py`输出全部配对列、同时区间及缺失项。Windows长任务使用隐藏进程和检查点，未设置计划任务。
