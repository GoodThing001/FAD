# 第十四轮有界合成测量执行配置

| 文件 | 内容 |
|---|---|
| `execution.json` | 唯一项目runner入口；合成技术测量，无正式开发 |
| `limits.json` | 原始起点、45分钟总时限、15分钟模型进程时限、4/12/8调用上限、输入和顺序 |
| `environment_lock.json` | 既有FAD环境规格副本；没有安装、升级或修改环境 |

执行源见[README](../../../scripts/reproduction/p12_ranking_round14_feasibility_20261026/README.md)，终态和已耗调用以[实际ledger](../../../evidence/p12_ranking_round14_feasibility_20261026/runs/p12_ranking_round14_feasibility_20261026/checkpoints/ledger.json)为准。上限包含失败尝试，无自动重试。原草案目录不作修改。

本批已完成并停止；这些配置不应再次启动同一预算。正式开发、TabICL、树模型、ERNIE、MLI及100种子确认均未执行。
