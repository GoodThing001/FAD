"""Single bounded process tree for the three registered stages."""
import csv
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    __package__='scripts.reproduction.one_shot_1000_predict_gain_v2_20261031'
from .common import ROOT,TAG,CFG,OUT,read,write

def main():
    import psutil
    assert not (OUT/'supervisor_started.json').exists(),'existing_launch_no_automatic_retry'
    plan=read(CFG/'frozen_plan.json');start=time.time();self_cpu=time.process_time();prior_children=resource.getrusage(resource.RUSAGE_CHILDREN)
    write(OUT/'supervisor_started.json',{'pid':os.getpid(),'start_unix':start,'absolute_task_deadline_unix':plan['task_deadline_unix'],
          'model_tree_wall_limit_seconds':plan['GPU_process_tree_wall_seconds_max'],'max_task_GPU_model_processes':1})
    peak_rss=0;peak_gpu=0;stages=[];child=None
    try:
        for stage in ['development','confirmation','candidates']:
            if stage=='confirmation':assert read(OUT/'development_independent_audit.json')['status']=='PASS_INDEPENDENT_CPU_REPLAY'
            if stage=='candidates':assert read(OUT/'confirmation_independent_audit.json')['status']=='PASS_INDEPENDENT_CPU_REPLAY'
            runid=TAG if stage=='candidates' else TAG+'_'+stage
            assert not (ROOT/'runs'/runid).exists(),'stage_already_has_run_directory'
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(plan['execution']['GPU_index']),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1')
            command=[sys.executable,'-B','scripts/run_experiment.py',f'configs/experiments/{TAG}/{stage}.json','--run-id',runid]
            with (OUT/(stage+'_runner_console.log')).open('x') as log:
                phase_start=time.time();child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write(OUT/(stage+'_runner_launch.json'),{'pid':child.pid,'command':command,'started_unix':phase_start,'run_id':runid})
                while child.poll() is None:
                    now=time.time()
                    if now>plan['task_deadline_unix'] or now-start>plan['GPU_process_tree_wall_seconds_max']:raise TimeoutError('frozen_absolute_deadline')
                    members=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
                    rss=0;pids=set()
                    for member in members:
                        try:rss+=member.memory_info().rss;pids.add(member.pid)
                        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                    gpu=0
                    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
                    for line in text.strip().splitlines():
                        pid,uuid,memory=[value.strip() for value in line.split(',')]
                        if int(pid) in pids and uuid==plan['execution']['GPU_UUID']:gpu+=float(memory)
                    peak_rss=max(peak_rss,rss/2**30);peak_gpu=max(peak_gpu,gpu/1024)
                    write(OUT/'resource_progress.json',{'stage':stage,'sample_unix':now,'task_process_tree_RSS_GiB':rss/2**30,'task_GPU_NVML_GiB':gpu/1024,'peak_RSS_GiB':peak_rss,'peak_GPU_GiB':peak_gpu})
                    if rss/2**30>plan['execution']['RSS_limit_GiB'] or gpu/1024>plan['execution']['GPU_limit_GiB']:raise MemoryError('frozen_resource_cap')
                    time.sleep(10)
                code=child.wait();expected=3 if stage=='candidates' else 0
                stages.append({'stage':stage,'wall_seconds':time.time()-phase_start,'return_code':code,'expected_exit_code':expected})
                assert code==expected,'registered_stage_failed_'+stage
                assert (ROOT/'runs'/runid/('PARKED' if stage=='candidates' else 'DONE')).is_file()
        children=resource.getrusage(resource.RUSAGE_CHILDREN)
        cost={'started_unix':start,'finished_unix':time.time(),'complete_tree_wall_seconds':time.time()-start,
              'supervisor_self_CPU_seconds':time.process_time()-self_cpu,
              'reaped_descendant_CPU_seconds':children.ru_utime+children.ru_stime-prior_children.ru_utime-prior_children.ru_stime,
              'peak_tree_RSS_GiB':peak_rss,'peak_task_GPU_NVML_GiB':peak_gpu,'stages':stages,
              'scope':'supervisor start through final registered stage completion; includes runner, model, audits and nvidia-smi sampling; report/package follows and is measured separately; nested stage costs are not additive'}
        cost['complete_tree_CPU_seconds']=cost['supervisor_self_CPU_seconds']+cost['reaped_descendant_CPU_seconds'];write(OUT/'process_tree_costs.json',cost)
        from .report import finalize
        final_start=time.time();final_cpu=time.process_time();finalize()
        write(OUT/'report_and_package_costs.json',{'wall_seconds':time.time()-final_start,'self_CPU_seconds':time.process_time()-final_cpu,'scope':'additional supervisor report and ZIP creation after registered stages; no child model process'})
        children=resource.getrusage(resource.RUSAGE_CHILDREN)
        write(OUT/'complete_process_tree_costs.json',{'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-self_cpu+children.ru_utime+children.ru_stime-prior_children.ru_utime-prior_children.ru_stime,
              'scope':'supervisor start through report/package completion; includes all reaped descendants and sampling; prior stage and report cost files are nested components',
              'peak_tree_RSS_GiB':peak_rss,'peak_task_GPU_NVML_GiB':peak_gpu,'monetary_cost':None})
        print('READY_FOR_REVIEW / PARKED',flush=True);return 0
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        write(OUT/'SUPERVISOR_FAILED.json',{'status':'STOPPED_NO_AUTOMATIC_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'stages':stages,
              'time_unix':time.time(),'ledger':read(OUT/'call_ledger.json') if (OUT/'call_ledger.json').exists() else None})
        print(traceback.format_exc(),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
