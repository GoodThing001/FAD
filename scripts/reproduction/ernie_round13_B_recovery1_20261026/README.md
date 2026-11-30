# ERNIE 路线 B 正式开发

独立B子集，配置与历史原件分离。科学候选只有B，机制对照不得晋级。实际状态以reports目录的批次终态、逐单元记录及独立审计为准。

- `preflight.py`：当前数据登记、正式种子占用、共享资源准入。
- `prepare.py`：共享精确划分、P12及既有PE/PKE。
- `encoder.py`：固定官方ERNIE PT/RND全表、部署查询与预定3行复核。
- `tabicl.py`：复用原Runtime/Recorder/fitted_state，240开发上下文、24独立上下文；官方save/load恢复计时不fit。
- `trees.py`：原固定参照，不改变CatBoost/RF特征。
- `driver.py`：nohup顺序调度，所有模型调用经run_experiment；失败停止。
- `common.py`：累计墙钟、内存与尝试先记账。
- `audit.py`：独立逐预测、划分、训练状态、保存树模型复核及距离分层。
- `analysis.py`：共同bootstrap、科学/成本门槛及独立的归因/资格判断。
- `checks.py`：只验证新增组装、预算、持久化接口及判定，复用通用可行性PASS。
