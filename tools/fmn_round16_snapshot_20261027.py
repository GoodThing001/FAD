"""Read-only progress and resource snapshots for the two authorized servers."""
from pathlib import Path
import argparse,base64,json,shlex,sys,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/fmn_round16_monitor_20261027'

REMOTE_CODE=r'''
import pathlib,json,time,subprocess,psutil,sqlite3,os
root=pathlib.Path(ROOT_LITERAL);out=root/'reports'/TAG_LITERAL;dev=out/DEV_LITERAL
def read(path):
 try:return json.loads(path.read_text(encoding='utf-8'))
 except (FileNotFoundError,json.JSONDecodeError):return None
result={'sample_unix':time.time(),'server':SERVER_LITERAL,'progress':{},'files':{},'seeds':[]}
for name in PROGRESS_NAMES:result['progress'][name]=read(dev/name)
for relative in FILE_NAMES:result['files'][relative]=read(out/relative)
for sf in sorted((dev/'seeds').glob('*')):
 if not sf.is_dir():continue
 row={'seed':sf.name,'last_modified_unix':sf.stat().st_mtime}
 marker=sf/MARKER_LITERAL
 row['complete']=marker.exists();row['complete_unix']=marker.stat().st_mtime if marker.exists() else None
 if SERVER_LITERAL=='5090':
  row['ledger']=read(sf/'call_ledger.json');row['native']=read(sf/'A0_native/complete.json')
  trace=read(sf/'A0_native/fit1/trace.json')
  if trace:row['native_updates']=len(trace.get('updates',[]));row['native_validations']=len(trace.get('validations',[]))
 file=sf/'predictions.sqlite'
 if file.exists():
  try:
   db=sqlite3.connect(file.as_uri()+'?mode=ro',uri=True,timeout=2)
   row['states']=dict(db.execute('SELECT state,count(*) FROM units GROUP BY state').fetchall())
   recent=db.execute("SELECT cost FROM units WHERE state='COMPLETE' ORDER BY rowid DESC LIMIT100".replace('LIMIT100','LIMIT 100')).fetchall()
   costs=[json.loads(x[0]) for x in recent if x[0]]
   row['recent_measured_unit_seconds']=[x.get('total_seconds',x.get('context_seconds',0)+x.get('prediction_seconds',0)) for x in costs]
   db.close()
  except (sqlite3.Error,ValueError) as exc:row['read_error']=str(exc)
 result['seeds'].append(row)
processes=[]
for proc in psutil.process_iter(['pid','name','cmdline','create_time']):
 try:
  cmd=' '.join(proc.info['cmdline'] or [])
  if any(tag in cmd for tag in PROCESS_TAGS):processes.append(proc);proc.cpu_percent(None)
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
psutil.cpu_percent(None);time.sleep(2)
result['processes']=[]
for proc in processes:
 try:result['processes'].append({'pid':proc.pid,'name':proc.name(),'cpu_percent':proc.cpu_percent(None),'RSS_GiB':proc.memory_info().rss/2**30,'threads':proc.num_threads(),'created_unix':proc.create_time()})
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
result['host']={'logical_cpus':psutil.cpu_count(),'cpu_percent':psutil.cpu_percent(None),'available_RAM_GiB':psutil.virtual_memory().available/2**30,'total_RAM_GiB':psutil.virtual_memory().total/2**30,'free_disk_GiB':psutil.disk_usage(str(root)).free/2**30}
result['gpu_samples']=[]
for i in range(3):
 result['gpu_samples'].append({'time_unix':time.time(),'csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit','--format=csv,noheader,nounits'],text=True).strip()})
 if i<2:time.sleep(1)
result['gpu_processes']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True).strip()
result['sample_finished_unix']=time.time();print(json.dumps(result,ensure_ascii=True))
'''


def main():
    p=argparse.ArgumentParser();p.add_argument('server',choices=['5090','3080']);a=p.parse_args()
    sys.path.insert(0,str(ROOT/'tools'))
    if a.server=='5090':
        from sync_remote import connect
        remote='/home/hzeng/project/FAD_REFRESH_20261021';tag='rna_round16_24h_r1_20261027';dev='development';marker='COMPLETE_FIXED.json'
        progress=['progress_gpu0.json','progress_gpu1.json','resources_active.json','stage_clock.json']
        files=['completion_gate.json','independent_array_audit.json','post_replay/call_ledger.json','post_replay/independent_model_replay.json','cost/call_ledger.json','cost/complete.json','postprocess_failure.json','development/FAILED.json','development/FAILED_gpu0.json','development/FAILED_gpu1.json','development/fixed_matrix_completion.json']
        tags=['rna_round16_24h_r1_20261027'];py='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
    else:
        from rna_round16_3080_remote_20261027 import connect,powershell
        remote=r'C:\Users\zh\project\FMN_R16_COLUMNS_20261027';tag='rna_round16_columns_3080_20261027';dev='background';marker='COMPLETE.json'
        progress=['worker0_progress.json','worker1_progress.json','resources.json','processes.json']
        files=['background/FAILED.json','background/worker0_FAILED.json','background/worker1_FAILED.json','background/COMPLETE.json','stage_decision.json','freeze_decision.json','recording1_pipeline_failed.json']
        tags=['rna_round16_columns_3080_20261027','rna_round16_columns_3080_recording1_20261027'];py=remote+r'\.venv_tabicl\Scripts\python.exe'
    code=REMOTE_CODE
    substitutions={'ROOT_LITERAL':remote,'TAG_LITERAL':tag,'DEV_LITERAL':dev,'MARKER_LITERAL':marker,'SERVER_LITERAL':a.server,'PROGRESS_NAMES':progress,'FILE_NAMES':files,'PROCESS_TAGS':tags}
    for key,value in substitutions.items():code=code.replace(key,repr(value))
    client=connect()
    try:
        if a.server=='5090':
            _,stdout,stderr=client.exec_command(py+' -c '+shlex.quote(code),timeout=60)
            value=stdout.read().decode('utf-8');error=stderr.read().decode('utf-8');assert stdout.channel.recv_exit_status()==0,error
        else:
            encoded=base64.b64encode(code.encode('utf-8')).decode('ascii')
            command="& '"+py+"' -X utf8 -c \"import base64;exec(base64.b64decode('"+encoded+"'))\""
            response=powershell(client,command);assert response['exit_code']==0,response['stderr'];value=response['stdout']
        result=json.loads(value);OUT.mkdir(exist_ok=True);path=OUT/(a.server+'_'+str(int(result['sample_unix']))+'.json');path.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({'snapshot':str(path),'data':result},ensure_ascii=True))
    finally:client.close()


if __name__=='__main__':main()
