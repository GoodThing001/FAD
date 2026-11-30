# 五臂KB固定轮数执行

common记录累计预算；prepare仅读取和复制不变来源；deep分别实现真实F/V选轮重拟合与固定轮数临时拟合；replay仅执行新K；audit读取保存数组重建选择、尺度、轮数和日程；costs与analysis仅读记录；driver由正式runner组织一次模型进程。

select_batch只接收真实已知标签及候选特征/ID。没有pool或holdout真值参数。临时拟合不访问V。原包、源码和终态保留。
