"""Transport and collection for the authorized bounded learning curve."""
from pathlib import Path
import argparse,json,shlex,stat,sys
from sync_remote import connect,_mkdirs
ROOT=Path(__file__).resolve().parents[1];REMOTE='/home/hzeng/project/FAD_REFRESH_20261021'
PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python';TAG='tabicl_label_coverage_20261027'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','launch','status','pull']);a=parser.parse_args()
    client=connect()
    try:
        if a.mode=='prepare':
            sftp=client.open_sftp()
            for dirname in ['configs/experiments/'+TAG,'scripts/reproduction/'+TAG]:
                for file in (ROOT/dirname).rglob('*'):
                    if file.is_file() and '__pycache__' not in file.parts:
                        target=REMOTE+'/'+file.relative_to(ROOT).as_posix();_mkdirs(sftp,target.rsplit('/',1)[0]);sftp.put(str(file),target)
            _mkdirs(sftp,REMOTE+'/reports/'+TAG);sftp.close()
            command='cd '+REMOTE+' && '+PY+' -B scripts/reproduction/'+TAG+'/resource_detection.py -o reports/'+TAG+'/resource_preflight.json'
        elif a.mode=='launch':
            code="""from pathlib import Path
import json,subprocess,time
root=Path(ROOT_VALUE);tag=TAG_VALUE
assert not (root/'runs'/(tag+'_execution')).exists()
plan=json.loads((root/'configs/experiments'/tag/'frozen_plan.json').read_text())
assert time.time()<plan['main_deadline_unix']
log=open(root/'reports'/tag/'launcher.log','x')
argv=['nohup','env','CUDA_VISIBLE_DEVICES=0','PYTHONHASHSEED=0','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',PY_VALUE,'-B','scripts/run_experiment.py','configs/experiments/'+tag+'/execution.json','--run-id',tag+'_execution']
process=subprocess.Popen(argv,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
receipt={'pid':process.pid,'run_id':tag+'_execution','launched_unix':time.time(),'argv':argv,'deadline_unix':plan['deadline_unix']}
(root/'reports'/tag/'launch_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
""".replace('ROOT_VALUE',repr(REMOTE)).replace('TAG_VALUE',repr(TAG)).replace('PY_VALUE',repr(PY))
            command='/usr/bin/python3 -c '+shlex.quote(code)
        elif a.mode=='status':
            code="""from pathlib import Path
import json
root=Path(ROOT_VALUE);tag=TAG_VALUE;folder=root/'reports'/tag
result={}
for name in ['progress.json','call_ledger.json','resources_active.json','main_COMPLETE.json','repeat_COMPLETE.json','main_FAILED.json','repeat_FAILED.json','PARTIAL.json','stage_decision.json']:
 p=folder/name
 result[name]=json.loads(p.read_text()) if p.exists() else None
result['run_markers']=[n for n in ['DONE','FAILED'] if (root/'runs'/(tag+'_execution')/n).exists()]
print(json.dumps(result))
""".replace('ROOT_VALUE',repr(REMOTE)).replace('TAG_VALUE',repr(TAG))
            command='/usr/bin/python3 -c '+shlex.quote(code)
        else:
            sftp=client.open_sftp()
            def pull(remote,local):
                local.mkdir(parents=True,exist_ok=True)
                for member in sftp.listdir_attr(remote):
                    src=remote+'/'+member.filename;dst=local/member.filename
                    if stat.S_ISDIR(member.st_mode):pull(src,dst)
                    elif not member.filename.endswith(('.pyc','.tmp')):sftp.get(src,str(dst))
            for dirname in ['reports/'+TAG,'runs/'+TAG+'_execution']:
                pull(REMOTE+'/'+dirname,ROOT/'evidence'/TAG/dirname)
            artifact=json.loads((ROOT/'evidence'/TAG/'reports'/TAG/'report_artifact.json').read_text(encoding='utf-8')) if (ROOT/'evidence'/TAG/'reports'/TAG/'report_artifact.json').exists() else None
            if artifact:
                target=ROOT/artifact['path'];assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True);sftp.get(REMOTE+'/'+artifact['path'],str(target))
            sftp.close();print(json.dumps({'collected':'evidence/'+TAG,'report':artifact}));return
        _,stdout,stderr=client.exec_command(command,timeout=90)
        output=stdout.read().decode('utf-8','replace');error=stderr.read().decode('utf-8','replace');code=stdout.channel.recv_exit_status()
        print(output);print(error);raise SystemExit(code)
    finally:client.close()

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    main()
