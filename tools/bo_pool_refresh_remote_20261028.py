"""Deploy, inspect and collect the authorized bounded pool study."""
from pathlib import Path
import argparse,json,shlex,stat,sys,time
from sync_remote import connect,_mkdirs
ROOT=Path(__file__).resolve().parents[1];TAG='bo_pool_refresh_20261028'
REMOTE='/home/hzeng/project/FAD_REFRESH_20261021';PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['deploy','probe','launch','status','pull','wait']);a=parser.parse_args()
    client=connect()
    try:
        if a.mode=='wait':
            s=client.open_sftp();started=time.time()
            while time.time()-started<90000:
                marker=None
                for name in ['DONE','FAILED']:
                    try:s.stat(REMOTE+'/runs/'+TAG+'_execution/'+name);marker=name;break
                    except FileNotFoundError:pass
                receipt={'time_unix':time.time(),'run_id':TAG+'_execution','marker':marker,'wait_only_no_model_calls':True}
                (ROOT/'reports'/TAG/'delivery_wait.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
                if marker:print(json.dumps(receipt));s.close();return
                time.sleep(45)
            s.close();raise TimeoutError('delivery_wait_limit_no_restart')
        if a.mode=='deploy':
            s=client.open_sftp()
            for folder in ['configs/experiments/'+TAG,'scripts/reproduction/'+TAG]:
                for f in (ROOT/folder).rglob('*'):
                    if not f.is_file() or '__pycache__' in f.parts:continue
                    dst=REMOTE+'/'+f.relative_to(ROOT).as_posix();_mkdirs(s,dst.rsplit('/',1)[0]);s.put(str(f),dst)
            _mkdirs(s,REMOTE+'/reports/'+TAG);s.close();print('deployed independent pool source/config');return
        if a.mode=='probe':
            code="""from pathlib import Path
import json,re,time,subprocess,psutil,importlib.metadata as m
root=Path(ROOT_VALUE);out=root/'reports'/TAG_VALUE;p=json.loads((root/'configs/experiments'/TAG_VALUE/'frozen_plan.json').read_text())
result={'time_unix':time.time(),'GPU_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'compute_process_csv':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True),'RAM_available_GiB':psutil.virtual_memory().available/2**30,'free_disk_GiB':psutil.disk_usage(root).free/2**30,'packages':{k:m.version(k) for k in p['numeric_environment']},'seed_conflicts':[]}
for f in (root/'configs/experiments').rglob('*.json'):
 if TAG_VALUE in str(f) or f.stat().st_size>400000:continue
 text=f.read_text(encoding='utf-8-sig',errors='replace')
 if re.search(r'(?<![\\d.])1700(?:0[1-9]|[12]\\d|30)(?![\\d.])',text):result['seed_conflicts'].append(str(f.relative_to(root)))
assert not result['seed_conflicts'],result['seed_conflicts']
assert result['packages']==p['numeric_environment'],'frozen_environment_changed'
gpu0=result['GPU_csv'].splitlines()[0].split(',');assert int(gpu0[0])==0 and float(gpu0[3])>=8*1024,'GPU0_insufficient_free_memory_for_fixed_P12'
result['admission_free_GPU_min_GiB']=8
result['admission_basis']='same fixed P12 learning-curve process measured1.470703GiB; current known+pool <=1703 rows versus prior2004; actual two-seed peak remains mandatory;28GiB is a cap, not a reservation'
assert result['RAM_available_GiB']>=24 and result['free_disk_GiB']>=10
assert not (root/'runs'/(TAG_VALUE+'_execution')).exists()
result['status']='PASS_RESOURCE_AND_SEED_ADMISSION';(out/'resource_admission.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
"""
            prefix='cd '+REMOTE+' && '+PY+' -B scripts/reproduction/'+TAG+'/resource_detection.py -o reports/'+TAG+'/resource_preflight.json && '
        elif a.mode=='launch':
            code="""from pathlib import Path
import json,subprocess,time
root=Path(ROOT_VALUE);tag=TAG_VALUE;out=root/'reports'/tag
assert not (root/'runs'/(tag+'_execution')).exists()
assert json.loads((out/'resource_admission.json').read_text())['status']=='PASS_RESOURCE_AND_SEED_ADMISSION'
log=(out/'launcher.log').open('x')
argv=['nohup','env','CUDA_VISIBLE_DEVICES=0','PYTHONHASHSEED=0','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',PY_VALUE,'-B','scripts/run_experiment.py','configs/experiments/'+tag+'/execution.json','--run-id',tag+'_execution']
process=subprocess.Popen(argv,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
v={'run_id':tag+'_execution','pid':process.pid,'argv':argv,'started_unix':time.time()};(out/'launch_receipt.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
""";prefix=''
        elif a.mode=='status':
            code="""from pathlib import Path
import json
root=Path(ROOT_VALUE);tag=TAG_VALUE;out=root/'reports'/tag;v={}
for name in ['progress.json','active_action.json','call_ledger.json','resources_active.json','precheck_budget_gate.json','model_COMPLETE.json','model_failure.json','execution_exception.json','NOT_COMPLETE.json','stage_decision.json','DONE.json']:
 f=out/name;v[name]=json.loads(f.read_text()) if f.exists() else None
v['run_markers']=[n for n in ['DONE','FAILED'] if (root/'runs'/(tag+'_execution')/n).exists()]
v['tail']=(out/'model_stdout.log').read_text()[-2500:] if (out/'model_stdout.log').exists() else ''
print(json.dumps(v))
""";prefix=''
        else:
            collection_started=time.time();s=client.open_sftp()
            def pull(remote,local):
                local.mkdir(parents=True,exist_ok=True)
                for member in s.listdir_attr(remote):
                    src=remote+'/'+member.filename;dst=local/member.filename
                    if stat.S_ISDIR(member.st_mode):pull(src,dst)
                    elif not member.filename.endswith(('.tmp','.pyc')):
                        if dst.exists() and dst.stat().st_size==member.st_size:continue
                        s.get(src,str(dst))
            dest=ROOT/'evidence'/TAG/'remote_delivery_20261028'
            for path in ['reports/'+TAG,'runs/'+TAG+'_execution']:pull(REMOTE+'/'+path,dest/path)
            source=dest/'reports'/TAG
            if (source/'report_artifact.json').exists():
                artifact=json.loads((source/'report_artifact.json').read_text(encoding='utf-8'));target=ROOT/artifact['path']
                if not target.exists():s.get(REMOTE+'/'+artifact['path'],str(target))
            terminal={}
            for marker in ['DONE','FAILED']:
                try:terminal[marker]=s.stat(REMOTE+'/runs/'+TAG+'_execution/'+marker).st_mtime
                except FileNotFoundError:pass
            launch=json.loads((source/'launch_receipt.json').read_text(encoding='utf-8'))
            receipt={'collection_started_unix':collection_started,'collection_finished_unix':time.time(),
              'collection_wall_seconds':time.time()-collection_started,'remote_run_marker_mtime_unix':terminal,
              'launch_receipt':launch,'remote_run_elapsed_seconds_at_marker':next(iter(terminal.values()))-launch['started_unix'] if terminal else None,
              'marker_precision':'SFTP modification time at second resolution','additional_model_calls':0}
            (ROOT/'reports'/TAG/'collection_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
            s.close();print(json.dumps({'recovered':str(dest)}));return
        code=code.replace('ROOT_VALUE',repr(REMOTE)).replace('TAG_VALUE',repr(TAG)).replace('PY_VALUE',repr(PY))
        command=prefix+PY+' -B -c '+shlex.quote(code)
        _,out,err=client.exec_command(command,timeout=120)
        stdout=out.read().decode('utf-8','replace');stderr=err.read().decode('utf-8','replace');status=out.channel.recv_exit_status()
        print(stdout);print(stderr)
        if a.mode=='probe' and status==0:
            (ROOT/'reports'/TAG/'resource_admission.json').write_text(json.dumps(json.loads(stdout.strip().splitlines()[-1]),indent=2)+'\n',encoding='utf-8')
        raise SystemExit(status)
    finally:client.close()

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    main()
