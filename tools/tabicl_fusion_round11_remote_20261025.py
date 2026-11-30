"""Deploy and run the authorized development and audit stages only."""
from __future__ import annotations

import argparse
from pathlib import Path
import posixpath
import shlex
import stat

from sync_remote import _mkdirs,connect

ROOT=Path(__file__).resolve().parents[1]
REMOTE="/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON="/home/hzeng/envs/FAD_env/bin/python"
PREFIX="tabicl_fusion_round11_20261025_"
CONFIG="configs/experiments/tabicl_fusion_round11_20261025_execution/"


def execute(client,command,timeout=600):
    _,out,err=client.exec_command(command,timeout=timeout)
    value=out.read().decode("utf-8","replace")+err.read().decode("utf-8","replace")
    print(value)
    code=out.channel.recv_exit_status()
    if code:
        raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("deploy","probe","checks","launch","status","pull","audit"))
    parser.add_argument("args",nargs="*")
    args=parser.parse_args()
    client=connect()
    try:
        if args.mode=="deploy":
            files=args.args or [str(p.relative_to(ROOT)).replace("\\","/") for folder in
                (ROOT/"scripts/reproduction/tabicl_fusion_round11_20261025",ROOT/CONFIG) for p in folder.rglob("*") if p.suffix in (".py",".json")]
            if not args.args:
                files += ["configs/experiments/tabicl_fusion_round11_20261025/"+name for name in ("frozen_plan.json","environment_lock.json","members.json","resource_budget.json","seed_manifest.json")]
            sftp=client.open_sftp()
            for name in files:
                _mkdirs(sftp,posixpath.dirname(REMOTE+"/"+name))
                sftp.put(str(ROOT/name),REMOTE+"/"+name)
            sftp.close();print("deployed",len(files),"development files")
        elif args.mode=="probe":
            code="""import os,json,time,pathlib,psutil,subprocess
root=pathlib.Path('/home/hzeng/project/FAD_REFRESH_20261021')
result={'checked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'logical_cpus':os.cpu_count(),'load':os.getloadavg(),'available_ram_gib':psutil.virtual_memory().available/2**30,'disk_free_gib':psutil.disk_usage(root).free/2**30,'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'project_training':[]}
for p in psutil.process_iter(['cmdline']):
 cmd=p.info['cmdline'] or []
 if any(x.endswith('run_experiment.py') for x in cmd):result['project_training'].append({'pid':p.pid,'command':' '.join(cmd)})
out=root/'reports/tabicl_fusion_round11_20261025/execution';out.mkdir(parents=True,exist_ok=True)
(out/('resources_'+time.strftime('%Y%m%dT%H%M%S',time.gmtime())+'.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result))
"""
            execute(client,PYTHON+" -c "+shlex.quote(code))
        elif args.mode in ("checks","audit"):
            script="scripts/reproduction/tabicl_fusion_round11_20261025/checks.py" if args.mode=="checks" else "tools/audit_tabicl_fusion_round11_20261025.py"
            command="cd "+shlex.quote(REMOTE)+" && env PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "+PYTHON+" "+script
            if args.mode=="audit":
                command+=" "+" ".join(shlex.quote(x) for x in args.args)
            execute(client,command)
        elif args.mode=="launch":
            config,run_id=args.args
            if not config.startswith(CONFIG) or not run_id.startswith(PREFIX):
                raise ValueError("round11_development_namespace")
            argv=["nohup","nice","-n","15","env","PYTHONHASHSEED=0","PYTHONUNBUFFERED=1","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1",PYTHON,"scripts/run_experiment.py",config,"--run-id",run_id]
            code="import pathlib,subprocess,json;root=pathlib.Path("+repr(REMOTE)+");assert not (root/'runs'/"+repr(run_id)+").exists();log=open(root/'runs'/"+repr(run_id+"_launcher.log")+",'x');p=subprocess.Popen("+repr(argv)+",cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);print(json.dumps({'pid':p.pid,'run_id':"+repr(run_id)+"}))"
            execute(client,"/usr/bin/python3 -c "+shlex.quote(code))
        elif args.mode=="status":
            code="""import pathlib,json
root=pathlib.Path('/home/hzeng/project/FAD_REFRESH_20261021/runs');rows=[]
for p in sorted(root.glob('tabicl_fusion_round11_20261025_*')):
 if not p.is_dir():continue
 f=p/'metrics.csv';rows.append({'run_id':p.name,'marker':next((x for x in ['DONE','FAILED'] if (p/x).exists()),'RUNNING'),'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,'candidate_cells':len(list((p/'checkpoints/cells').glob('*T_TABICL.json'))),'control_cells':len(list((p/'checkpoints/cells').glob('*B_*.json'))),'tail':(p/'stdout.log').read_text()[-700:] if (p/'stdout.log').exists() else ''})
print(json.dumps(rows))
"""
            execute(client,"/usr/bin/python3 -c "+shlex.quote(code))
        else:
            sftp=client.open_sftp()
            def copy(remote,local):
                local.mkdir(parents=True,exist_ok=True)
                for item in sftp.listdir_attr(remote):
                    child=remote+"/"+item.filename;target=local/item.filename
                    if stat.S_ISDIR(item.st_mode):copy(child,target)
                    elif not item.filename.endswith(".pyc") and (not target.exists() or target.stat().st_size!=item.st_size):sftp.get(child,str(target))
            for name in args.args:
                if name=="reports":copy(REMOTE+"/reports/tabicl_fusion_round11_20261025/execution",ROOT/"reports/tabicl_fusion_round11_20261025/execution")
                elif name.startswith(PREFIX):copy(REMOTE+"/runs/"+name,ROOT/"evidence/tabicl_fusion_round11_20261025/runs"/name)
                else:raise ValueError(name)
                print("pulled",name)
            sftp.close()
    finally:
        client.close()


if __name__=="__main__":
    main()
