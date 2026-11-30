"""Transport for the bounded route B feasibility task."""
from pathlib import Path
import argparse, json, shlex, stat
from sync_remote import connect, _mkdirs

ROOT=Path(__file__).resolve().parents[1]
REMOTE='/home/hzeng/project/FAD_REFRESH_20261021'
OUT=ROOT/'reports/ernie_round13_feasibility_20261026'

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['probe','command','push','pull','launch']);p.add_argument('items',nargs='*');a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    c=connect()
    try:
        if a.mode=='probe':
            code="""import os,json,psutil,subprocess,pathlib,time
r={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'cpus':os.cpu_count(),'load':os.getloadavg(),'ram_available_gib':psutil.virtual_memory().available/2**30,'disk_free_gib':psutil.disk_usage('/home/hzeng').free/2**30,'gpus':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'gpu_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True),'env_dirs':[str(p) for p in pathlib.Path('/home/hzeng/envs').iterdir()],'training':[]}
for p in psutil.process_iter(['cmdline']):
 cmd=p.info['cmdline'] or []
 if any(x.endswith('run_experiment.py') for x in cmd):r['training'].append({'pid':p.pid,'cmd':cmd})
print(json.dumps(r))"""
            cmd='/home/hzeng/envs/FAD_env/bin/python -c '+shlex.quote(code)
        elif a.mode=='command':cmd=a.items[0]
        elif a.mode=='launch':
            stage=a.items[0]
            if stage not in ('ernie','tabicl'):raise ValueError(stage)
            py='/home/hzeng/envs/ernie_round13_feasibility_20261026/bin/python' if stage=='ernie' else '/home/hzeng/envs/FAD_env/bin/python'
            run='ernie_round13_feasibility_20261026_'+stage
            argv=['nohup','env','CUDA_VISIBLE_DEVICES=0','PYTHONHASHSEED=0','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',py,'scripts/run_experiment.py','configs/experiments/ernie_round13_feasibility_20261026/'+stage+'.json','--run-id',run]
            code='import pathlib,subprocess,json;root=pathlib.Path('+repr(REMOTE)+');assert not (root/"runs"/'+repr(run)+').exists();log=open(root/"runs"/'+repr(run+'_launcher.log')+',"x");p=subprocess.Popen('+repr(argv)+',cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);print(json.dumps({"pid":p.pid,"run_id":'+repr(run)+'}))'
            cmd='/usr/bin/python3 -c '+shlex.quote(code)
        else:
            s=c.open_sftp()
            def pull(remote,local):
                local.mkdir(parents=True,exist_ok=True)
                for x in s.listdir_attr(remote):
                    r=remote+'/'+x.filename;l=local/x.filename
                    if stat.S_ISDIR(x.st_mode):pull(r,l)
                    elif not x.filename.endswith('.pyc'):s.get(r,str(l))
            for item in a.items:
                if a.mode=='push':
                    local=ROOT/item
                    files=[local] if local.is_file() else [x for x in local.rglob('*') if x.is_file() and '__pycache__' not in str(x)]
                    for x in files:
                        r=REMOTE+'/'+x.relative_to(ROOT).as_posix();_mkdirs(s,r.rsplit('/',1)[0]);s.put(str(x),r)
                else:
                    remote=REMOTE+'/'+item;local=OUT/'remote'/item
                    if stat.S_ISDIR(s.stat(remote).st_mode):pull(remote,local)
                    else:local.parent.mkdir(parents=True,exist_ok=True);s.get(remote,str(local))
            s.close();return
        _,o,e=c.exec_command(cmd,timeout=90)
        text=o.read().decode('utf-8','replace');err=e.read().decode('utf-8','replace');code=o.channel.recv_exit_status()
        print(text);print(err)
        if a.mode=='probe':(OUT/'resource_preflight.json').write_text(text,encoding='utf-8')
        raise SystemExit(code)
    finally:c.close()

if __name__=='__main__':main()
