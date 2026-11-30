from pathlib import Path
import json,time,psutil
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_vs_tabicl_greedy_20261029';run=root/'runs/tabpfn35_vs_tabicl_greedy_20261029_execution';result={'time_unix':time.time(),'run_markers':[n for n in ['DONE','FAILED'] if (run/n).exists()]}
result['saved_context_audits']=len(list((out/'array_audits').glob('*.json')))
for name in ['call_ledger.json','progress.json','active_action.json','repeat_progress.json','synthetic_admission.json','complete_budget_admission.json','execution_FAILED.json','audit_FAILED.json','independent_array_audit.json','independent_repeats.json','stage_decision.json','runner_lifecycle.json']:
    if (out/name).exists():result[name]=json.loads((out/name).read_text())
if 'active_action.json' in result:
    spec=result['active_action.json'];folder=out/'actions'/spec['id'];p=out/'action_logs'/(spec['id']+'.log')
    if (folder/'FAILED.json').exists():result['worker_failure']=json.loads((folder/'FAILED.json').read_text())
    if p.exists() and (folder/'FAILED.json').exists():result['worker_log_tail']=p.read_text(errors='replace')[-3000:]
if (run/'FAILED').exists():result['log_tail']=(out/'nohup.log').read_text(errors='replace')[-5000:]
print(json.dumps(result))
