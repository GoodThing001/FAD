"""Isolated 3080 transport; credentials stay inside the user-supplied SFTP config."""
from pathlib import Path
import argparse,base64,json,warnings,sys
warnings.filterwarnings('ignore',category=DeprecationWarning)
import paramiko
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/rna_round16_columns_3080_20261027'
REMOTE=r'C:\Users\zh\project\FMN_R16_COLUMNS_20261027'
SFTP_ROOT='/C:/Users/zh/project/FMN_R16_COLUMNS_20261027'
PYTHON=r'D:\anaconda\envs\fad\python.exe'


def connect():
    config=json.loads((ROOT/'.vscode/sftp.3080.json').read_text(encoding='utf-8-sig'))
    client=paramiko.SSHClient();client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    kwargs={'hostname':config['host'],'port':int(config.get('port',22)),'username':config['username'],'timeout':15,'auth_timeout':15}
    if config.get('password'):kwargs.update(password=config['password'],look_for_keys=False,allow_agent=False)
    elif config.get('privateKeyPath'):kwargs['key_filename']=str(Path(config['privateKeyPath']).expanduser())
    client.connect(**kwargs);return client


def powershell(client,code):
    code="$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "+code
    encoded=base64.b64encode(code.encode('utf-16le')).decode('ascii')
    _,o,e=client.exec_command('powershell -NoProfile -EncodedCommand '+encoded,timeout=60)
    out=o.read().decode('utf-8','replace');err=e.read().decode('utf-8','replace');rc=o.channel.recv_exit_status()
    return {'exit_code':rc,'stdout':out,'stderr':err}


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['probe','command','push','bootstrap','launch','prepare-local','launch-recording']);p.add_argument('items',nargs='*');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);c=connect()
    try:
        if a.mode=='probe':
            commands={'identity':'whoami','gpu':'nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv,noheader,nounits',
              'host':"Get-CimInstance Win32_OperatingSystem | Select-Object Caption,TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json -Compress",
              'processes':"Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress",
              'environment':"& '"+PYTHON+"' -c \"import sys,json,importlib.metadata as m; names=['torch','numpy','pandas','scipy','scikit-learn','einops','huggingface-hub','safetensors','psutil','tabicl']; installed={d.metadata['Name'].lower():d.version for d in m.distributions()}; print(json.dumps({'python':sys.version,'executable':sys.executable,'versions':{n:installed.get(n) for n in names}}))\""}
            result={k:powershell(c,v) for k,v in commands.items()}
            path=OUT/'resource_probe.json';assert not path.exists();path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
        elif a.mode=='bootstrap':
            command='"'+PYTHON.replace('python.exe','pythonw.exe')+'" -X utf8 -B "'+REMOTE+'\\scripts\\reproduction\\rna_round16_columns_3080_20261027\\bootstrap.py"'
            code="([wmiclass]'Win32_Process').Create('"+command+"','"+REMOTE+"',$null) | Select-Object ProcessId,ReturnValue | ConvertTo-Json -Compress"
            result=powershell(c,code);(OUT/'environment_launch.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False));raise SystemExit(result['exit_code'])
        elif a.mode=='command':
            result=powershell(c,a.items[0]);print(json.dumps(result,ensure_ascii=False));raise SystemExit(result['exit_code'])
        elif a.mode=='launch':
            executable=REMOTE+'\\.venv_tabicl\\Scripts\\pythonw.exe'
            command='"'+executable+'" -X utf8 -B "'+REMOTE+'\\scripts\\reproduction\\rna_round16_columns_3080_20261027\\pipeline.py"'
            code="([wmiclass]'Win32_Process').Create('"+command+"','"+REMOTE+"',$null) | Select-Object ProcessId,ReturnValue | ConvertTo-Json -Compress"
            result=powershell(c,code);path=OUT/'pipeline_launch.json';assert not path.exists();path.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False));raise SystemExit(result['exit_code'])
        elif a.mode=='launch-recording':
            executable=REMOTE+'\\.venv_tabicl\\Scripts\\pythonw.exe'
            command='"'+executable+'" -X utf8 -B "'+REMOTE+'\\scripts\\reproduction\\rna_round16_columns_3080_recording1_20261027\\pipeline.py"'
            code="([wmiclass]'Win32_Process').Create('"+command+"','"+REMOTE+"',$null) | Select-Object ProcessId,ReturnValue | ConvertTo-Json -Compress"
            result=powershell(c,code);path=OUT/'recording1_pipeline_launch.json';assert not path.exists();path.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False));raise SystemExit(result['exit_code'])
        elif a.mode=='prepare-local':
            s=c.open_sftp()
            try:s.stat(SFTP_ROOT+'/reports/rna_round16_columns_3080_20261027/environment_ready.json')
            except OSError:pass
            else:print('Original environment preparation completed; no handoff needed.');s.close();return
            s.close();handoff={'reason':'same official Windows wheel delivered from local network; original direct download had no bytes','model_calls_before_handoff':0,'stopped_owned_preparation_processes':[],'new_processes':[]}
            for name,filename in [('environment_launch.json','bootstrap.py'),('pipeline_launch.json','pipeline.py')]:
                launch=json.loads((OUT/name).read_text(encoding='utf-8'));pid=int(json.loads(launch['stdout'])['ProcessId'])
                check=powershell(c,'Get-CimInstance Win32_Process -Filter "ProcessId='+str(pid)+'" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress')
                if check['stdout'].strip():
                    process=json.loads(check['stdout']);assert filename in process['CommandLine'] and REMOTE in process['CommandLine']
                    stopped=powershell(c,'taskkill /PID '+str(pid)+' /T /F');assert stopped['exit_code']==0
                    handoff['stopped_owned_preparation_processes'].append({'pid':pid,'entrypoint':filename})
            for filename,executable in [('prepare_local_wheel.py',PYTHON.replace('python.exe','pythonw.exe')),('pipeline_local_wheel.py',REMOTE+'\\.venv_tabicl\\Scripts\\pythonw.exe')]:
                command='"'+executable+'" -X utf8 -B "'+REMOTE+'\\scripts\\reproduction\\rna_round16_columns_3080_20261027\\'+filename+'"'
                result=powershell(c,"([wmiclass]'Win32_Process').Create('"+command+"','"+REMOTE+"',$null) | Select-Object ProcessId,ReturnValue | ConvertTo-Json -Compress")
                info=json.loads(result['stdout']);assert result['exit_code']==0 and info['ReturnValue']==0;handoff['new_processes'].append({'entrypoint':filename,**info})
            path=OUT/'environment_download_handoff.json';assert not path.exists();path.write_text(json.dumps(handoff,indent=2),encoding='utf-8')
            s=c.open_sftp();s.put(str(path),SFTP_ROOT+'/reports/rna_round16_columns_3080_20261027/'+path.name);s.close();print(json.dumps(handoff))
        else:
            s=c.open_sftp()
            def mkdir(path):
                if not path or path=='/':return
                try:s.stat(path)
                except OSError:mkdir(path.rsplit('/',1)[0]);s.mkdir(path)
            for item in a.items:
                local=ROOT/item
                files=[local] if local.is_file() else [f for f in local.rglob('*') if f.is_file() and '__pycache__' not in f.parts]
                for f in files:
                    remote=SFTP_ROOT+'/'+f.relative_to(ROOT).as_posix();mkdir(remote.rsplit('/',1)[0]);s.put(str(f),remote)
            s.close()
    finally:c.close()


if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    main()
