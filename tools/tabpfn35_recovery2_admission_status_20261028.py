from pathlib import Path
import json,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_recovery2_20261028';started=time.time()
while time.time()-started<40 and not (out/'complete_budget_admission.json').exists() and not (out/'execution_FAILED.json').exists():time.sleep(2)
v={}
for name in ['complete_budget_admission.json','progress.json','call_ledger.json','active_action.json','execution_FAILED.json','audit_FAILED.json']:
 p=out/name
 if p.exists():v[name]=json.loads(p.read_text())
v['disk_bytes_recorded']=sum(p.stat().st_size for p in out.glob('actions/**/*') if p.is_file())
print(json.dumps(v))
