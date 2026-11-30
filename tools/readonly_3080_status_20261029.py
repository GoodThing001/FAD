"""One-off lightweight SSH observation without database or remote file writes."""
from pathlib import Path
import base64
import json
from datetime import datetime, timedelta, timezone
from rna_round16_3080_remote_20261027 import connect, powershell, REMOTE

ROOT = Path(__file__).resolve().parents[1]
CODE = r'''
from pathlib import Path
import time,json,subprocess,psutil
root=Path(ROOT_VALUE);out=root/'reports/rna_round16_columns_3080_recovery1_20261028';dev=out/'background'
def read(path):
    try:
        with path.open('rb') as f:raw=f.read()
        return json.loads(raw.decode('utf-8-sig'))
    except (FileNotFoundError,json.JSONDecodeError) as exc:return {'read_error':type(exc).__name__}
v={'sample_unix':time.time(),'scope':'one-off read-only: no databases, writes, model imports or process changes','progress':{},'markers':{},'processes':[]}
for name in ['worker0_progress.json','worker1_progress.json','resources.json','processes.json']:v['progress'][name]=read(dev/name)
for name in ['background/FAILED.json','background/worker0_FAILED.json','background/worker1_FAILED.json','background/COMPLETE.json','background/worker0_DONE.json','background/worker1_DONE.json','stage_decision.json','cumulative_call_ledger.json']:
    p=out/name;v['markers'][name]=read(p) if p.exists() else None
v['seeds']=[]
for folder in sorted((dev/'seeds').glob('*')):
    if folder.is_dir():
        p=folder/'COMPLETE.json';v['seeds'].append({'seed':folder.name,'complete':p.exists(),'completed_unix':p.stat().st_mtime if p.exists() else None})
for i in range(2):
    pid=v['progress'][f'worker{i}_progress.json'].get('pid')
    if pid is None:continue
    try:
        p=psutil.Process(pid);v['processes'].append({'pid':pid,'running':p.is_running(),'name':p.name(),'created_unix':p.create_time(),'RSS_GiB':p.memory_info().rss/2**30,'CPU_user_seconds':p.cpu_times().user,'CPU_system_seconds':p.cpu_times().system,'command':p.cmdline()})
    except (psutil.NoSuchProcess,psutil.AccessDenied) as exc:v['processes'].append({'pid':pid,'read_error':type(exc).__name__})
v['GPU_csv']=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
v['host']={'available_RAM_GiB':psutil.virtual_memory().available/2**30,'free_disk_GiB':psutil.disk_usage(str(root)).free/2**30}
v['sample_finished_unix']=time.time();print(json.dumps(v,ensure_ascii=True))
'''


def main():
    code = CODE.replace('ROOT_VALUE', repr(REMOTE))
    encoded = base64.b64encode(code.encode('utf-8')).decode('ascii')
    client = connect()
    try:
        exe = REMOTE + r'\.venv_tabicl\Scripts\python.exe'
        r = powershell(client, "& '" + exe + "' -X utf8 -B -c \"import base64;exec(base64.b64decode('" + encoded + "'))\"")
        if r['exit_code'] != 0:
            raise RuntimeError(r['stderr'])
        value = json.loads(r['stdout'])
    finally:
        client.close()
    folder = ROOT / 'reports/3080_readonly_status_20261029'
    folder.mkdir(parents=True, exist_ok=True)
    stamp = str(int(value['sample_unix']))
    (folder / ('status_' + stamp + '.json')).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    workers = [value['progress'][f'worker{i}_progress.json'] for i in range(2)]
    accepted = sum(w['ledger']['accepted'] for w in workers)
    now = value['sample_unix']
    remaining = 299700 - accepted
    previous = []
    for path in (ROOT / 'reports/fmn_round16_recovery1_monitor_20261028').glob('3080_*_review.json'):
        row = json.loads(path.read_text(encoding='utf-8'))
        if 'beijing_time' not in row or 'accepted' not in row:
            continue
        epoch = datetime.fromisoformat(row['beijing_time']).timestamp()
        if 60 <= now - epoch and row['accepted'] <= accepted:
            previous.append((epoch, row['accepted'], path.name))
    rates = []
    tz = timezone(timedelta(hours=8))
    for hours in [0.5, 1, 2, 4, 8]:
        choices = [row for row in previous if now - row[0] >= hours * 3600]
        if not choices:
            continue
        epoch, count, source = max(choices)
        rate = (accepted - count) * 3600 / (now - epoch)
        eta = remaining / rate if rate > 0 else None
        rates.append({'window_hours': (now - epoch) / 3600, 'source': source,
                      'added_outputs': accepted - count, 'outputs_per_hour': rate,
                      'remaining_hours': eta,
                      'estimated_predictions_finish_beijing': datetime.fromtimestamp(now + eta * 3600, tz).isoformat() if eta is not None else None})
    summary = {'beijing_time': datetime.fromtimestamp(now, tz).isoformat(), 'accepted': accepted,
               'total_outputs': 299700, 'remaining_outputs': remaining, 'percent': accepted * 100 / 299700,
               'complete_audited_seeds': sum(row['complete'] for row in value['seeds']),
               'total_seeds': 60, 'workers': workers, 'processes': value['processes'],
               'markers': value['markers'], 'GPU_csv': value['GPU_csv'], 'host': value['host'],
               'recent_rates': rates, 'new_model_calls': 0, 'remote_writes': 0}
    path = folder / ('summary_' + stamp + '.json')
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'summary_path': str(path), 'data': summary}, ensure_ascii=False))


if __name__ == '__main__':
    main()
