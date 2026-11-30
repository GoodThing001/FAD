# 有限池五臂离线比较

`common.py`固定当前P12、种子及累计账；`deep.py`实现五成员真实验证与重新拟合；`tabicl.py`复用固定Runtime及Recorder；`replay.py`处理五臂及批次返回；`audit.py`只读取保存数组；`analysis.py`形成完整或停止报告；`driver.py`限制资源与24小时墙钟，`launch.py`接入实验运行器。

冻结方案为`configs/experiments/bo_pool_refresh_20261028/frozen_plan.md`。不导入历史active_learning_deep，不生成表外候选。前两个正式种子预算预检通过后才自动继续余下28种子；不创建周期监控。
