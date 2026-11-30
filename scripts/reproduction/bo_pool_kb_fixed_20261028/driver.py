"""One bounded replacement process followed by saved-record analysis only."""
import argparse,os,subprocess,sys,time,traceback,resource,signal
import psutil
from .common import ROOT,CFG,OUT,TAG,read,write


def cpu_lifecycle():
    a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime+a.ru_stime+b.ru_utime+b.ru_stime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    p=read(CFG/'frozen_plan.json');process=None;failure=None;samples=[];peak_rss=None;peak_gpu=None
    assert read(OUT/'reuse_admission.json')['status']=='PASS_UNCHANGED_REUSE_AND_FIXED_EPOCH_INTERFACE'
    assert not (OUT/'GPU_stage_start.json').exists(),'no automatic model resume'
    start=time.time();cpu_start=cpu_lifecycle();wallcap=86400-p['inherited_GPU_seconds']
    try:
        with (OUT/'model_stdout.log').open('x',encoding='utf-8') as log:
            argv=[sys.executable,'-B','-m','scripts.reproduction.'+TAG+'.replay']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(p['resource_caps']['GPU_index']),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            process=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(OUT/'model_process.json',{'pid':process.pid,'argv':argv,'started_unix':start,'remaining_GPU_wall_cap_seconds':wallcap,'inherited_GPU_seconds':p['inherited_GPU_seconds']})
            while process.poll() is None:
                elapsed=time.time()-start
                if elapsed>=wallcap:raise TimeoutError('inherited_cumulative24h_GPU_budget')
                try:
                    parent=psutil.Process(process.pid);members=[parent]+parent.children(recursive=True)
                    rss=sum(v.memory_info().rss for v in members if v.is_running())/2**30
                except psutil.NoSuchProcess:
                    if process.poll() is not None:break
                    raise
                peak_rss=rss if peak_rss is None else max(peak_rss,rss)
                if rss>24:raise MemoryError('host_RSS_24GiB_cap')
                raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                owned={v.pid for v in members};gpu=0.
                for line in raw.strip().splitlines():
                    fields=line.split(',')
                    if len(fields)==2 and fields[0].strip().isdigit() and int(fields[0]) in owned:gpu+=float(fields[1].strip())/1024
                peak_gpu=gpu if peak_gpu is None else max(peak_gpu,gpu)
                if gpu>28:raise MemoryError('GPU_process_28GiB_cap')
                value={'time_unix':time.time(),'model_wall_seconds':elapsed,'current_RSS_GiB':rss,'peak_tree_RSS_GiB':peak_rss,'current_process_GPU_GiB':gpu,'peak_GPU_process_GiB':peak_gpu}
                samples.append(value);write(OUT/'resources_active.json',value);time.sleep(1)
            if process.returncode!=0:failure='model_stage_exit_'+str(process.returncode)
    except BaseException as exc:
        failure=repr(exc)
        if process and process.poll() is None:os.killpg(process.pid,signal.SIGTERM);process.wait()
        write(OUT/'execution_exception.json',{'reason':failure,'traceback':traceback.format_exc()})
    finally:
        elapsed=time.time()-start
        write(OUT/'model_stage_cost.json',{'wall_seconds':elapsed,'inherited_GPU_seconds':p['inherited_GPU_seconds'],'cumulative_GPU_seconds':p['inherited_GPU_seconds']+elapsed,
          'CPU_lifecycle_seconds':cpu_lifecycle()-cpu_start,'CPU_scope':'driver plus reaped model and nvidia-smi children; preceding wrapper imports excluded',
          'peak_tree_RSS_GiB':peak_rss,'peak_GPU_process_GiB':peak_gpu,'GPU_peak_method':'one-second complete-process nvidia-smi samples; allocator lifetime peak separately recorded; intersample transient unknown',
          'samples':samples,'failure':failure,'measurement':'full replacement child process wall including startup, models, saved-seed audits and shutdown'})
    if failure:
        write(OUT/'NOT_COMPLETE.json',{'status':'NOT_COMPLETE','reason':failure,'complete_seeds':sum((OUT/'seeds'/str(s)/'COMPLETE.json').exists() for s in p['seeds'])});raise RuntimeError(failure)
    from .audit import audit_all
    assert audit_all(),'incomplete saved-array audit'
    from .analysis import summarize
    finals,stage=summarize();finals.to_csv(a.output,index=False)
    write(OUT/'DONE.json',{'status':stage['status'],'science_matrix_complete':True,'cost_scope_unresolved':True,'batch_outputs':750,'final_outputs':150,'additional_audit_model_calls':0})
