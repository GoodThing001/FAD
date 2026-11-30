from pathlib import Path
import json,time,psutil
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_recovery1_20261028';v={'time_unix':time.time()}
for name in ['call_ledger.json','progress.json','active_action.json','synthetic_admission.json','complete_budget_admission.json','execution_FAILED.json','audit_FAILED.json','stage_decision.json']:
    p=out/name
    if p.exists():v[name]=json.loads(p.read_text())
active=v.get('active_action.json',{}).get('id')
for p in [out/'nohup.log',out/'action_logs'/f'{active}.log']:
    if p.exists():v[str(p.relative_to(root))]=p.read_text(errors='replace')[-6500:]
v['run_markers']=[p.name for p in (root/'runs/tabpfn35_native_recovery1_20261028_execution').glob('*') if p.name in ['DONE','FAILED']]
print(json.dumps(v))
