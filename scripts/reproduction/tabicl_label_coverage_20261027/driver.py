"""No-overlap bounded execution with full-process resource accounting."""
import argparse,ctypes,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.tabicl_label_coverage_20261027.common import CFG,OUT,read,write,prepare
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.process_accounting import ProcessInfo


def execute(stage,p,model_wall):
    started=time.perf_counter();peak_gpu=None;peak_rss=0.;samples=0
    lib=ctypes.CDLL('libnvidia-ml.so.1');assert lib.nvmlInit_v2()==0;handle=ctypes.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(p['resource_caps']['physical_gpu'],ctypes.byref(handle))==0
    command=[sys.executable,'-B','-m','scripts.reproduction.tabicl_label_coverage_20261027.worker','--stage',stage]
    with (OUT/(stage+'.log')).open('x') as log:
        proc=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(OUT/'owned_process.json',{'pid':proc.pid,'stage':stage,'physical_GPU':p['resource_caps']['physical_gpu'],'model_processes':1})
        try:
            while True:
                elapsed=time.perf_counter()-started
                if time.time()>p['deadline_unix'] or model_wall+elapsed>18000:raise TimeoutError('cumulative_execution_budget')
                if stage=='main' and time.time()>p['main_deadline_unix']:raise TimeoutError('main_wall_reserve')
                count=ctypes.c_uint(256);arr=(ProcessInfo*256)()
                assert lib.nvmlDeviceGetComputeRunningProcesses_v3(handle,ctypes.byref(count),arr)==0
                gpu=next((int(arr[i].usedGpuMemory) for i in range(count.value) if arr[i].pid==proc.pid),None)
                if gpu is not None:
                    assert gpu!=2**64-1;peak_gpu=max(peak_gpu or 0,gpu);samples+=1
                    if gpu>28*2**30:raise MemoryError('GPU_process_28GiB')
                rss=psutil.Process().memory_info().rss
                try:
                    child=psutil.Process(proc.pid);rss+=child.memory_info().rss
                    for descendant in child.children(recursive=True):rss+=descendant.memory_info().rss
                except psutil.NoSuchProcess:pass
                peak_rss=max(peak_rss,rss)
                if rss>24*2**30:raise MemoryError('host_RSS_24GiB')
                waited,status,usage=os.wait4(proc.pid,os.WNOHANG)
                record={'stage':stage,'elapsed_seconds':elapsed,'cumulative_model_process_seconds':model_wall+elapsed,
                    'full_GPU_process_peak_GiB':peak_gpu/2**30 if peak_gpu is not None else None,
                    'process_tree_peak_RSS_GiB':peak_rss/2**30,'NVML_samples':samples}
                if waited:
                    proc.returncode=os.waitstatus_to_exitcode(status)
                    record.update(returncode=proc.returncode,full_child_CPU_seconds=usage.ru_utime+usage.ru_stime,
                        child_peak_RSS_GiB=usage.ru_maxrss/2**20,includes_interpreter_startup=True)
                    write(OUT/(stage+'_resources.json'),record)
                    assert proc.returncode==0,stage+'_worker_failed_no_retry'
                    return elapsed
                if samples%25==0:write(OUT/'resources_active.json',record)
                time.sleep(.1)
        except BaseException:
            if proc.returncode is None:
                os.killpg(proc.pid,signal.SIGKILL);_,status,usage=os.wait4(proc.pid,0);proc.returncode=os.waitstatus_to_exitcode(status)
            write(OUT/(stage+'_resource_failure.json'),{'stage':stage,'full_GPU_process_peak_GiB':peak_gpu/2**30 if peak_gpu is not None else None,
                'process_tree_peak_RSS_GiB':peak_rss/2**30,'elapsed_seconds':time.perf_counter()-started,'traceback':traceback.format_exc()})
            raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    p=read(CFG/'frozen_plan.json');assert not (OUT/'call_ledger.json').exists()
    initial={k:0 for k in ['contexts_attempted','contexts_completed','predicts_attempted','predicts_completed','views_charged','views_completed','model_loads_attempted','model_loads_completed']}
    write(OUT/'call_ledger.json',initial)
    try:
        assert time.time()<p['main_deadline_unix']<p['deadline_unix']
        gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
        uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        assert not any(uuid in line for line in gpu.splitlines()),'selected_GPU_conflicts_with_existing_job'
        prepare();total=execute('main',p,0.);total+=execute('repeat',p,total)
        write(OUT/'model_stage_complete.json',{'status':'COMPLETE_306_MODEL_UNITS','model_process_wall_seconds':total})
        result=subprocess.run([sys.executable,'-B','-m','scripts.reproduction.tabicl_label_coverage_20261027.analysis'],cwd=ROOT,
            timeout=max(1,p['deadline_unix']-time.time()))
        assert result.returncode==0,'saved_array_review_or_report_failed'
        assert time.time()<=p['deadline_unix'],'total_wall_boundary'
        Path(a.output).write_text('status\nDONE_FIXED_TABICL_LEARNING_CURVE\n',encoding='utf-8')
    except BaseException as exc:
        write(OUT/'PARTIAL.json',{'status':'PARTIAL','reason':repr(exc),'traceback':traceback.format_exc(),
            'ledger':read(OUT/'call_ledger.json'),'no_automatic_retry':True,'time_unix':time.time()})
        Path(a.output).write_text('status\nPARTIAL\n',encoding='utf-8');return 4
    return 0


if __name__=='__main__':sys.exit(main())
