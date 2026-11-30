from pathlib import Path
import json,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_recovery2_20261028';started=time.time()
while time.time()-started<35 and not (out/'synthetic_admission.json').exists() and not (out/'execution_FAILED.json').exists():time.sleep(2)
v={}
for name in ['synthetic_admission.json','execution_FAILED.json','call_ledger.json','progress.json']:
 if (out/name).exists():v[name]=json.loads((out/name).read_text())
for flow in ['P','C']:
 folder=out/'actions'/('synthetic_'+flow)
 v[flow]={}
 for variant in ['original','single','changed']:
  p=folder/variant/'forward_precision_actual.json'
  if p.exists():v[flow][variant]=json.loads(p.read_text())
 p=folder/'synthetic_comparison.json'
 if p.exists():v[flow]['single_vs_batch']=json.loads(p.read_text())
print(json.dumps(v))
