"""Compare saved read-only snapshots; no remote operations or model calls."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json
ROOT=Path(__file__).resolve().parents[1]

def accepted(value):
    return sum(sum(n for state,n in row.get('states',{}).items() if state in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE']) for row in value['seeds'])

def main():
    folder=ROOT/'reports/fmn_round16_recovery1_monitor_20261028'
    paths=sorted(p for p in folder.glob('3080_*.json') if p.stem[5:].isdigit());path=paths[-1];previous=paths[-2]
    v=json.loads(path.read_text(encoding='utf-8'));old=json.loads(previous.read_text(encoding='utf-8'))
    workers=[v['progress'][f'worker{i}_progress.json'] for i in range(2)]
    counts={k:sum(w['ledger'].get(k,0) for w in workers) for k in workers[0]['ledger']}
    count=accepted(v);delta=count-accepted(old);seconds=v['sample_unix']-old['sample_unix']
    resources=v['progress']['resources.json'];deadline=v['progress']['processes.json']['deadline_unix'];pids={p['pid'] for p in v['processes']}
    names=['background/FAILED.json','background/worker0_FAILED.json','background/worker1_FAILED.json','background/COMPLETE.json','stage_decision.json','cumulative_call_ledger.json']
    markers={k:v['files'].get(k) for k in names}
    checks={'accepted_growing':delta>0,'active_model_PIDs':all(w['pid'] in pids for w in workers),'RSS_within_cap':resources['peak_combined_RSS_GiB']<=20,'device_memory_within_cap':resources['peak_device_used_GiB']<=11,'calls_within_caps':counts['contexts_attempted']<=299700 and counts['predicts_attempted']<=299700 and counts['views_charged']<=2397600,'no_failure_markers':all(markers[k] is None for k in names[:3]),'progress_fresh':max(v['sample_unix']-w['time_unix'] for w in workers)<120,'not_terminal':markers['background/COMPLETE.json'] is None and markers['stage_decision.json'] is None}
    record={'beijing_time':datetime.fromtimestamp(v['sample_unix'],timezone(timedelta(hours=8))).isoformat(),'snapshot':str(path.relative_to(ROOT)),'previous_snapshot':str(previous.relative_to(ROOT)),'accepted':count,'accepted_change':delta,'seconds_since_previous':seconds,'accepted_SQLite':count,'accepted_worker_progress':counts['accepted'],'complete_seeds':sum(bool(row['complete']) for row in v['seeds']),'cumulative_ledger':counts,'workers':[{k:w[k] for k in ['pid','time_unix','seed','phase','unit']} for w in workers],'markers':markers,'resources':resources,'processes':v['processes'],'gpu_samples':v['gpu_samples'],'remaining_outputs':299700-count,'remaining_context_attempts':299700-counts['contexts_attempted'],'remaining_predict_attempts':299700-counts['predicts_attempted'],'remaining_views':2397600-counts['views_charged'],'remaining_deadline_seconds':deadline-v['sample_unix'],'recent_accepted_per_hour':delta/seconds*3600,'throughput_only_estimated_remaining_hours':(299700-count)/(delta/seconds)/3600 if delta>0 else None,'checks':checks,'assessment':'HEALTHY_GROWING_NO_ACTION' if all(checks.values()) else 'REVIEW_REQUIRED','new_model_calls_from_check':0,'notification_decision':'DONT_NOTIFY' if all(checks.values()) else 'REVIEW_REQUIRED'}
    target=path.with_name(path.stem+'_review.json');assert not target.exists(),'preserve existing review'
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:record[k] for k in ['beijing_time','accepted','accepted_change','complete_seeds','cumulative_ledger','workers','resources','remaining_outputs','assessment','checks']},ensure_ascii=False))
if __name__=='__main__':main()
