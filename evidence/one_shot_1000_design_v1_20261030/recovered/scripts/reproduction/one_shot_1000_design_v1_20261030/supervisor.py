"""Bound the one authorized process tree and retain full lifecycle costs."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import psutil

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    __package__='scripts.reproduction.one_shot_1000_design_v1_20261030'
from .common import ROOT,CFG,OUT,EVIDENCE,TAG,read,write

def main():
    assert not (OUT/'supervisor_started.json').exists(),'one_launch_only'
    assert not (OUT/'call_ledger.json').exists()
    assert read(EVIDENCE/'CPU_RULE_TESTS_PASS.json')['status']=='PASS_CPU_RULES'
    started=psutil.Process().create_time();cpu=0.;r=read(OUT/'execution_resource_manifest.json')
    assert started<r['task_deadline_unix']
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    gpu=next([v.strip() for v in line.split(',')] for line in lines if line.split(',')[0].strip()==str(r['physical_GPU_index']))
    free=float(gpu[4])/1024;total=float(gpu[3])/1024;limit=min(28.,free-2.,total)
    assert float(gpu[5])<10 and limit>=4.,'no_qualified_free_GPU'
    assert psutil.virtual_memory().available>=26*2**30 and psutil.disk_usage(ROOT).free>=5*2**30
    r.update(hostname=socket.gethostname(),GPU_name=gpu[2],GPU_uuid=gpu[1],free_GPU_GiB=free,total_GPU_GiB=total,GPU_limit_GiB=limit,
        model_process_start_bound_unix=started,model_deadline_unix=started+6*3600,admitted_unix=started)
    write(OUT/'execution_resource_manifest.json',r);write(OUT/'supervisor_started.json',{'pid':os.getpid(),'started_unix':started})
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu[1],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
    cmd=[sys.executable,'-B','scripts/run_experiment.py',f'configs/experiments/{TAG}/execution.json','--run-id',TAG]
    peak_rss=0.;peak_gpu=0.;violation=None;last_status=0.;samples=0
    with (OUT/'runner_console.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(OUT/'runner_launch.json',{'pid':process.pid,'command':cmd,'started_unix':time.time()})
        while True:
            child,wait_status,usage=os.wait4(process.pid,os.WNOHANG)
            if child:
                process.returncode=os.waitstatus_to_exitcode(wait_status);break
            tree=[psutil.Process(os.getpid())]+psutil.Process(os.getpid()).children(recursive=True)
            live=[]
            for p in tree:
                try:live.append((p.pid,p.memory_info().rss))
                except psutil.NoSuchProcess:pass
            rss=sum(v for _,v in live)/2**30;peak_rss=max(peak_rss,rss);pids={p for p,_ in live}
            gpu_memory=0.
            try:
                result=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
                for line in result.strip().splitlines():
                    pid,memory=line.split(',')
                    if int(pid) in pids:gpu_memory+=float(memory)/1024
            except (subprocess.SubprocessError,ValueError):
                write(OUT/'resource_sample_failure.json',{'time_unix':time.time(),'error':'GPU_process_memory_unavailable'})
            peak_gpu=max(peak_gpu,gpu_memory);samples+=1;now=time.time()
            if rss>24:violation='process_tree_RSS_limit'
            if gpu_memory>limit:violation='GPU_process_memory_limit'
            if now>r['model_deadline_unix']:violation='model_process_6h_limit'
            if now>r['task_deadline_unix']:violation='task_calendar_24h_limit'
            if violation:
                write(OUT/'RESOURCE_STOP.json',{'reason':violation,'time_unix':now,'tree_RSS_GiB':rss,'model_NVML_GiB':gpu_memory})
                for p in reversed(psutil.Process(process.pid).children(recursive=True)):
                    try:p.kill()
                    except psutil.NoSuchProcess:pass
                try:psutil.Process(process.pid).kill()
                except psutil.NoSuchProcess:pass
            if now-last_status>=15:
                write(OUT/'resource_progress.json',{'time_unix':now,'tree_RSS_GiB':rss,'peak_tree_RSS_GiB':peak_rss,'GPU_process_GiB':gpu_memory,'peak_GPU_process_GiB':peak_gpu,'samples':samples})
                last_status=now
            time.sleep(1)
    costs={'status':'PARKED' if process.returncode==3 else 'STOPPED','return_code':process.returncode,'started_unix':started,'finished_unix':time.time(),
        'complete_tree_wall_seconds':time.time()-started,'complete_tree_CPU_seconds':usage.ru_utime+usage.ru_stime+time.process_time()-cpu,
        'runner_tree_CPU_seconds':usage.ru_utime+usage.ru_stime,'supervisor_self_CPU_seconds':time.process_time()-cpu,
        'scope':'supervisor + runner + all descendants; nested stages are not additive','peak_tree_RSS_GiB_sampled':peak_rss,'peak_model_NVML_GiB_sampled':peak_gpu,'samples':samples,
        'GPU_limit_GiB':limit,'RSS_limit_GiB':24,'CPU_numeric_threads_limit':2,'resource_violation':violation,'monetary_cost':None}
    write(OUT/'process_costs.json',costs)
    return process.returncode

if __name__=='__main__':raise SystemExit(main())
