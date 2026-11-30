"""Automatic staged development -> frozen confirmation -> audit/report workflow."""
from __future__ import annotations
import hashlib,json,os,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PY='/home/hzeng/envs/FAD_env/bin/python';NP='/home/hzeng/envs/nupack_env_py39/bin/python'
PREFIX='refresh20261021'
def config(name):return f'configs/experiments/refresh_20261021/{name}.json'
def rid(name):return PREFIX+'_'+name
def start(name,python=PY):
    folder=ROOT/'runs'/rid(name)
    if (folder/'DONE').exists():return None
    if folder.exists():raise RuntimeError(f'Existing incomplete run requires inspection: {folder}')
    log=(ROOT/'runs'/(rid(name)+'_launcher.log')).open('x')
    proc=subprocess.Popen(['nohup','nice','-n','15',python,'scripts/run_experiment.py',config(name),'--run-id',rid(name)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,start_new_session=True)
    log.close();return proc
def wait(name,proc):
    if proc is not None:
        code=proc.wait()
        if code!=0:raise RuntimeError(f'{name} failed with rc {code}')
    if not (ROOT/'runs'/rid(name)/'DONE').exists():raise RuntimeError(f'{name} has no DONE')
def verify_deployment():
    manifest=json.loads((ROOT/'deployed_source_manifest.json').read_text())
    for p,h in manifest.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,f'Deployed source changed: {p}'
def main():
    (ROOT/'runs').mkdir(exist_ok=True);(ROOT/'reports').mkdir(exist_ok=True)
    lock=ROOT/'reports/orchestrator.lock'
    # Atomic exclusive lock prevents duplicate server dispatch.
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        verify_deployment()
        n=start('nupack',NP);g=start('gpu_sequence')
        # The 4-worker CPU pilot may still be finishing. Keep the total <=8.
        while not (ROOT/'runs'/rid('smoke')/'DONE').exists():
            if (ROOT/'runs'/rid('smoke')/'FAILED').exists():raise RuntimeError('Classical model smoke failed')
            time.sleep(10)
        a=start('sequence')
        wait('nupack',n)
        import shutil
        f=ROOT/'data/features/refresh_20261021';f.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'runs'/rid('nupack')/'metrics.csv',f/'nupack.csv')
        wait('sequence',a)
        b=start('structure');wait('structure',b)
        s=start('selection');wait('selection',s)
        wait('gpu_sequence',g)
        gs=start('gpu_structure');wait('gpu_structure',gs)
        subprocess.run([PY,'tools/summarize_refresh_20261021.py','freeze'],cwd=ROOT,check=True)
        c=start('confirmation');wait('confirmation',c)
        m=start('motif');wait('motif',m)
        d=start('dock');wait('dock',d)
        subprocess.run([PY,'tools/summarize_refresh_20261021.py','report'],cwd=ROOT,check=True)
        (ROOT/'reports/COMPLETE.json').write_text(json.dumps({'status':'complete','at':time.time(),'all_stages_DONE':True},indent=2))
    except Exception as e:
        (ROOT/'reports/ORCHESTRATOR_FAILED.json').write_text(json.dumps({'error':str(e),'at':time.time()},indent=2));raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
