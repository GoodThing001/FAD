from pathlib import Path
import os,select,json,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_recovery2_20261028';run=root/'runs/tabpfn35_native_recovery2_20261028_execution';receipt=json.loads((out/'launch_receipt.json').read_text())
if not any((run/n).exists() for n in ['DONE','FAILED']):time.sleep(45)
p=json.loads((out/'progress.json').read_text());c=json.loads((out/'call_ledger.json').read_text());v={'time_unix':time.time(),'main':p['complete_main_outputs'],'new_actions_complete':p['completed_actions'],'last':p['last']['id'],'calls':c,'run_markers':[n for n in ['DONE','FAILED'] if (run/n).exists()]}
for name in ['execution_FAILED.json','audit_FAILED.json','stage_decision.json']:
 if (out/name).exists():v[name]=json.loads((out/name).read_text())
print(json.dumps(v))
