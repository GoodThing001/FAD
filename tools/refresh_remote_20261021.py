"""Deploy only the new, frozen experiment to an isolated server workspace."""
from __future__ import annotations
import argparse,hashlib,json,posixpath,shlex,sys,tarfile
from pathlib import Path
from sync_remote import connect,run,_mkdirs

ROOT=Path(__file__).resolve().parents[1]
REMOTE='/home/hzeng/project/FAD_REFRESH_20261021'
PY='/home/hzeng/envs/FAD_env/bin/python'
NP='/home/hzeng/envs/nupack_env_py39/bin/python'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['push','run','launch','status','pull','probe','driver']);ap.add_argument('args',nargs='*');args=ap.parse_args();c=connect()
    try:
        if args.mode=='push':
            paths=['scripts/run_experiment.py','scripts/reproduction/refresh_features_20261021.py','scripts/reproduction/refresh_benchmark_20261021.py','scripts/reproduction/refresh_nupack_20261021.py','scripts/reproduction/refresh_gpu_20261021.py','tools/refresh_orchestrate_20261021.py','tools/summarize_refresh_20261021.py','data/registry.csv','data/active_dataset.json','data/latest_20261021','configs/experiments/refresh_20261021']
            paths.append('scripts/reproduction/refresh_dock_20261021.py')
            s=c.open_sftp();count=0;manifest={}
            for raw in paths:
                p=ROOT/raw
                for f in sorted(p.rglob('*')) if p.is_dir() else [p]:
                    if not f.is_file() or '__pycache__' in f.parts:continue
                    rel=f.relative_to(ROOT).as_posix();remote=REMOTE+'/'+rel;_mkdirs(s,posixpath.dirname(remote));s.put(str(f),remote);manifest[rel]=hashlib.sha256(f.read_bytes()).hexdigest();count+=1
            d=ROOT/'reports/dataset_refresh_20261021';d.mkdir(parents=True,exist_ok=True)
            (d/'deployed_source_manifest.json').write_text(json.dumps(manifest,indent=2))
            s.put(str(d/'deployed_source_manifest.json'),REMOTE+'/deployed_source_manifest.json');s.close();print('pushed',count,'files to isolated workspace',REMOTE)
        elif args.mode=='run':print(run(c,args.args[0],timeout=120))
        elif args.mode=='probe':
            code="import sys,json,pathlib;sys.path.insert(0,'.');import pandas as pd;from scripts.reproduction.refresh_nupack_20261021 import compute;s=pd.read_csv('data/latest_20261021/dataset.csv').Sequence.iloc[0];i,r=compute((0,s,30));print(json.dumps({'nupack_columns':len(r),'full_mfe':r['nupack_full_mfe'],'official_defect_error':r['_validation_abs_error']}))"
            print(run(c,'cd '+shlex.quote(REMOTE)+' && '+shlex.quote(NP)+' -c '+shlex.quote(code),timeout=90))
            code="import psutil,shutil,json,pathlib,os;root=pathlib.Path('.');m=psutil.virtual_memory();d=shutil.disk_usage(root);r={'cpu_count':os.cpu_count(),'load':os.getloadavg(),'available_memory_gb':m.available/2**30,'disk_free_gb':d.free/2**30,'cpu_workers':4,'nupack_workers':3,'gpu_workers':1,'gpu_index':0};(root/'reports').mkdir(exist_ok=True);(root/'reports/resources.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))"
            print(run(c,'cd '+shlex.quote(REMOTE)+' && '+shlex.quote(PY)+' -c '+shlex.quote(code),timeout=20))
        elif args.mode=='driver':
            argv=['nohup','nice','-n','15','env','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=0','CUBLAS_WORKSPACE_CONFIG=:4096:8',PY,'tools/refresh_orchestrate_20261021.py']
            code=f"import subprocess,pathlib,json;root=pathlib.Path({REMOTE!r});assert not (root/'reports/orchestrator.lock').exists();log=open(root/'orchestrator.log','x');p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);print(json.dumps({{'driver_pid':p.pid}}))"
            print(run(c,'/usr/bin/python3 -c '+shlex.quote(code),timeout=20))
        elif args.mode=='launch':
            config,rid=args.args[:2];env=NP if 'nupack' in config else PY
            argv=['nohup','nice','-n','15','env','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=0','CUBLAS_WORKSPACE_CONFIG=:4096:8',env,'scripts/run_experiment.py',config,'--run-id',rid]
            code=f"import subprocess,pathlib,json;root=pathlib.Path({REMOTE!r});(root/'runs').mkdir(exist_ok=True);assert not (root/'runs'/{rid!r}).exists();log=open(root/'runs'/({rid!r}+'_launcher.log'),'x');p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);print(json.dumps({{'pid':p.pid,'run_id':{rid!r}}}))"
            print(run(c,'/usr/bin/python3 -c '+shlex.quote(code),timeout=20))
        elif args.mode=='status':
            code=f"import pathlib,json;root=pathlib.Path({REMOTE!r});out=[]\nfor p in sorted((root/'runs').glob('*')):\n if not p.is_dir():continue\n f=p/'metrics.csv';out.append({{'id':p.name,'marker':next((x for x in ['DONE','FAILED','PARKED'] if (p/x).exists()),'RUNNING'),'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,'tail':(p/'stdout.log').read_text()[-900:] if (p/'stdout.log').exists() else ''}})\nprint(json.dumps(out,indent=2))"
            print(run(c,'/usr/bin/python3 -c '+shlex.quote(code),timeout=20))
        elif args.mode=='pull':
            import stat
            dest=ROOT/'evidence/refresh_20261021';s=c.open_sftp()
            def rec(r,l):
                l.mkdir(parents=True,exist_ok=True)
                for a in s.listdir_attr(r):
                    if stat.S_ISDIR(a.st_mode):rec(r+'/'+a.filename,l/a.filename)
                    elif a.filename.endswith(('.csv','.json','.jsonl','.md','.log','.png')) or a.filename in ['DONE','FAILED']:
                        s.get(r+'/'+a.filename,str(l/a.filename))
            for name in args.args or ['reports']:
                rec(REMOTE+'/'+name,dest/name)
            s.close();print('pulled to',dest)
    finally:c.close()
if __name__=='__main__':main()
