from pathlib import Path
import json,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_recovery2_20261028';run=root/'runs/tabpfn35_native_recovery2_20261028_execution';read=lambda p:json.loads(p.read_text())
p=read(out/'progress.json');c=read(out/'call_ledger.json');a=read(out/'active_action.json');v={'time_unix':time.time(),'new_actions_completed':p['completed_actions'],'main_outputs_completed':p['complete_main_outputs'],'last_complete':p['last']['id'],'current':a['id'],'current_elapsed_seconds':a['elapsed_seconds'],'current_sampled_RSS_GiB':a['peak_RSS_GiB'],'current_sampled_GPU_GiB':a['peak_GPU_process_GiB'],'calls':c,'remaining_model_seconds':86400-c['GPU_seconds'],'remaining_absolute_seconds':1793306814.6371996-time.time(),'official_run_markers':[n for n in ['DONE','FAILED'] if (run/n).exists()]}
for name in ['execution_FAILED.json','audit_FAILED.json','stage_decision.json']:
 if (out/name).exists():v[name]=read(out/name)
print(json.dumps(v))
