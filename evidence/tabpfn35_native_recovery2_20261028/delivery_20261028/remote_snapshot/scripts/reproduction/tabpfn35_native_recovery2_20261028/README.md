# 独立TabPFN35执行层

固定方案：configs/experiments/tabpfn35_native_recovery2_20261028/frozen_plan.json。官方算法保持不变，适配器仅固定接口、采集原生视图和训练统计。worker每进程一个新上下文；driver负责单GPU顺序执行、尝试记账、资源边界与完整预算准入；audit/analysis只读取保存数组，不加载模型。

入口通过scripts/run_experiment.py调用launch.py。合成3上下文9预测、主矩阵180/180、重复18/18、完整冷计时18/18，总计219/225/1800视图。失败停止，已有action目录不自动重试。环境安装和权重下载与科学矩阵分列；一份通用权重供各独立进程只读加载。
