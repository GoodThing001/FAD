from pathlib import Path
import json,psutil,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_vs_tabicl_greedy_20261029/execution_preparation';p=out/'cpu_environment_verification/execution_receipt.json'
v={'time_unix':time.time(),'complete':p.exists(),'log':(out/'cpu_verification.log').read_text(errors='replace')[-4000:]}
if p.exists():v['receipt']=json.loads(p.read_text())
print(json.dumps(v))
