"""Deploy, execute, and retrieve only the frozen ninth-round experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import posixpath
import shlex
import stat
import time

from sync_remote import _mkdirs,connect

ROOT=Path(__file__).resolve().parents[1]
REMOTE="/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON="/home/hzeng/envs/FAD_env/bin/python"
PREFIX="configs/experiments/rnafm_round9_20261025/"


def execute(client,command,timeout=120):
    _,out,err=client.exec_command(command,timeout=timeout)
    text=out.read().decode("utf-8","replace")+err.read().decode("utf-8","replace")
    code=out.channel.recv_exit_status()
    print(text)
    if code:
        raise SystemExit(code)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("deploy","probe","check","audit","launch","status","pull"))
    parser.add_argument("args",nargs="*")
    args=parser.parse_args()
    client=connect()
    try:
        if args.mode=="deploy":
            files=args.args or [str(p.relative_to(ROOT)).replace("\\","/") for d in
                (ROOT/"scripts/reproduction/rnafm_round9_20261025",ROOT/PREFIX) for p in d.rglob("*")
                if p.suffix in (".py",".json",".csv")]+["tests/test_rnafm_round9_20261025.py"]
            sftp=client.open_sftp()
            for relative in files:
                _mkdirs(sftp,posixpath.dirname(REMOTE+"/"+relative))
                sftp.put(str(ROOT/relative),REMOTE+"/"+relative)
            sftp.close()
            print("deployed",len(files),"round9 files")
        elif args.mode=="probe":
            code="import os,json,psutil,subprocess;print(json.dumps({'load':os.getloadavg(),'available_gib':psutil.virtual_memory().available/2**30,'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'project_training':[(p.pid,' '.join(p.info['cmdline'] or [])) for p in psutil.process_iter(['cmdline']) if any('run_experiment.py' in x for x in (p.info['cmdline'] or []))]}))"
            execute(client,PYTHON+" -c "+shlex.quote(code))
        elif args.mode=="check":
            execute(client,"cd "+shlex.quote(REMOTE)+" && env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "+PYTHON+" scripts/reproduction/rnafm_round9_20261025/checks.py")
        elif args.mode=="audit":
            run_id=args.args[0]
            if not run_id.startswith("rnafm_round9_20261025_"):
                raise ValueError(run_id)
            execute(client,"cd "+shlex.quote(REMOTE)+" && env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "+PYTHON+" tools/audit_rnafm_round9_20261025.py "+shlex.quote(run_id),timeout=600)
        elif args.mode=="launch":
            config,run_id=args.args
            if not config.startswith(PREFIX) or not run_id.startswith("rnafm_round9_20261025_"):
                raise ValueError("round9_namespace")
            argv=["nohup","nice","-n","15","env","PYTHONUNBUFFERED=1","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",PYTHON,
                  "scripts/run_experiment.py",config,"--run-id",run_id]
            code="import pathlib,subprocess,json;root=pathlib.Path("+repr(REMOTE)+");assert not (root/'runs'/"+repr(run_id)+").exists();log=open(root/'runs'/"+repr(run_id+"_launcher.log")+",'x');p=subprocess.Popen("+repr(argv)+",cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);print(json.dumps({'pid':p.pid,'run_id':"+repr(run_id)+"}))"
            execute(client,"/usr/bin/python3 -c "+shlex.quote(code))
        elif args.mode=="status":
            code="import pathlib,json;out=[];root=pathlib.Path("+repr(REMOTE)+")\nfor p in sorted((root/'runs').glob('rnafm_round9_20261025_*')):\n if not p.is_dir():continue\n f=p/'metrics.csv';g=p/'checkpoints/progress.json';out.append({'id':p.name,'marker':next((m for m in ['DONE','FAILED'] if (p/m).exists()),'RUNNING'),'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,'progress':json.loads(g.read_text()) if g.exists() else None,'cells':len(list((p/'checkpoints/cells').glob('*.json'))),'tail':(p/'stdout.log').read_text()[-500:] if (p/'stdout.log').exists() else ''})\nprint(json.dumps(out))"
            execute(client,"/usr/bin/python3 -c "+shlex.quote(code))
        else:
            sftp=client.open_sftp()
            def copy(remote,local):
                local.mkdir(parents=True,exist_ok=True)
                for item in sftp.listdir_attr(remote):
                    child=remote+"/"+item.filename
                    if stat.S_ISDIR(item.st_mode):
                        copy(child,local/item.filename)
                    elif not item.filename.endswith(".pyc"):
                        target=local/item.filename
                        if not target.exists() or target.stat().st_size!=item.st_size:
                            sftp.get(child,str(target))
            for name in args.args:
                if name=="reports":
                    copy(REMOTE+"/reports/rnafm_round9_20261025",ROOT/"reports/rnafm_round9_20261025")
                elif name=="checks":
                    target=ROOT/"reports/rnafm_round9_20261025/implementation_checks.json"
                    sftp.get(REMOTE+"/reports/rnafm_round9_20261025/implementation_checks.json",str(target))
                else:
                    if not name.startswith("rnafm_round9_20261025_"):
                        raise ValueError(name)
                    copy(REMOTE+"/runs/"+name,ROOT/"evidence/rnafm_round9_20261025/runs"/name)
                print("pulled",name)
            sftp.close()
    finally:
        client.close()


if __name__=="__main__":
    main()
