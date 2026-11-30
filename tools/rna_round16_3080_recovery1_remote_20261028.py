"""Existing SSH transport for the isolated 3080 recording recovery."""
from pathlib import Path
import argparse,base64,json,sys
from rna_round16_3080_remote_20261027 import connect,powershell,REMOTE,SFTP_ROOT

ROOT=Path(__file__).resolve().parents[1];TAG='rna_round16_columns_3080_recovery1_20261028'
PY=REMOTE+r'\.venv_tabicl\Scripts\python.exe'


def invoke(client,code):
    encoded=base64.b64encode(code.encode('utf-8')).decode('ascii')
    ps="$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1'; & '"+PY+"' -X utf8 -B -c \"import base64;exec(base64.b64decode('"+encoded+"'))\""
    return powershell(client,ps)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['push','preflight','prepare','launch','status','pull-records']);a=parser.parse_args()
    client=connect()
    try:
        if a.mode=='push':
            s=client.open_sftp()
            def mkdir(path):
                try:s.stat(path)
                except OSError:
                    parent=path.rsplit('/',1)[0]
                    if parent and parent!=path:mkdir(parent)
                    s.mkdir(path)
            for dirname in ['configs/experiments/'+TAG,'scripts/reproduction/'+TAG]:
                for file in (ROOT/dirname).rglob('*'):
                    if file.is_file() and '__pycache__' not in file.parts:
                        target=SFTP_ROOT+'/'+file.relative_to(ROOT).as_posix();mkdir(target.rsplit('/',1)[0]);s.put(str(file),target)
            mkdir(SFTP_ROOT+'/reports/'+TAG);s.close();print(json.dumps({'pushed':TAG}));return
        if a.mode=='launch':
            s=client.open_sftp()
            with s.open(SFTP_ROOT+'/reports/'+TAG+'/reuse_admission.json') as f:admission=json.loads(f.read().decode('utf-8'))
            assert admission['status']=='PASS_ACCEPTED_RESULT_REUSE'
            try:s.stat(SFTP_ROOT+'/runs/'+TAG+'_background')
            except FileNotFoundError:pass
            else:raise RuntimeError('recovery_run_already_exists_no_duplicate_launch')
            s.close()
            executable=REMOTE+r'\.venv_tabicl\Scripts\pythonw.exe'
            command='"'+executable+'" -X utf8 -B "'+REMOTE+'\\scripts\\reproduction\\'+TAG+'\\pipeline.py"'
            code="([wmiclass]'Win32_Process').Create('"+command+"','"+REMOTE+"',$null) | Select-Object ProcessId,ReturnValue | ConvertTo-Json -Compress"
            result=powershell(client,code);print(json.dumps(result,ensure_ascii=True));raise SystemExit(result['exit_code'])
        if a.mode=='pull-records':
            s=client.open_sftp();copied=[]
            for name in ['preflight.json','recording_checks.json','scientific_source_contract.json','reuse_admission.json',
                         'unaccepted_prior_attempts.json','launch_receipt.json','background/processes.json']:
                remote=SFTP_ROOT+'/reports/'+TAG+'/'+name;target=ROOT/'reports'/TAG/name
                try:
                    with s.open(remote,'rb') as f:data=f.read()
                except FileNotFoundError:continue
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():assert target.read_bytes()==data,'existing_admission_record_changed'
                else:target.write_bytes(data)
                copied.append(name)
            s.close();print(json.dumps({'recovered_records':copied}));return
        if a.mode=='preflight':
            code="""from pathlib import Path
import json,time,subprocess,psutil,importlib.metadata as m
root=Path(ROOT_VALUE);folder=root/'reports'/TAG_VALUE
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
owned=[]
for p in psutil.process_iter(['pid','name','cmdline']):
 try:
  cmd=' '.join(p.info['cmdline'] or [])
  if ('background_worker' in cmd or 'background_driver' in cmd) and 'FMN_R16' in cmd:owned.append({'pid':p.pid,'command':cmd})
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
value={'time_unix':time.time(),'GPU_csv':gpus,'GPU_processes':processes,'available_RAM_GiB':psutil.virtual_memory().available/2**30,'free_disk_GiB':psutil.disk_usage(str(root)).free/2**30,'old_model_workers':owned,'versions':{n:m.version(n) for n in ['torch','numpy','scipy','pandas','scikit-learn']},'model_calls':0}
(folder/'preflight.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
"""
        elif a.mode=='prepare':
            code="""import os,sys
os.chdir(ROOT_VALUE);sys.path.insert(0,ROOT_VALUE)
from scripts.reproduction.rna_round16_columns_3080_recovery1_20261028.prepare import main
main()
print('PASS_ZERO_MODEL_RECORDING_AND_REUSE_ADMISSION')
"""
        else:
            code="""from pathlib import Path
import json
folder=Path(ROOT_VALUE)/'reports'/TAG_VALUE
value={}
for name in ['preflight.json','recording_checks.json','scientific_source_contract.json','reuse_admission.json','launch_receipt.json','background/worker0_progress.json','background/worker1_progress.json','background/resources.json','background/FAILED.json','background/worker0_FAILED.json','background/worker1_FAILED.json','background/COMPLETE.json']:
 p=folder/name
 value[name]=json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
print(json.dumps(value))
"""
        code=code.replace('ROOT_VALUE',repr(REMOTE)).replace('TAG_VALUE',repr(TAG))
        result=invoke(client,code)
        print(json.dumps(result,ensure_ascii=True));raise SystemExit(result['exit_code'])
    finally:client.close()


if __name__=='__main__':main()
