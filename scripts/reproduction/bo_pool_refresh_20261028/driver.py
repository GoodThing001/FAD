"""One-GPU execution, hard wall/resource limits, saved-array audit and report."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from .common import ROOT,CFG,OUT,TAG,read,write

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    p=read(CFG/'frozen_plan.json');start=time.time();process=None;failure=None;resources=[];peak_rss=0.;peak_gpu=0.;last_sample=0
    try:
        assert not (OUT/'GPU_stage_start.json').exists(),'no_automatic_resume'
        with (OUT/'model_stdout.log').open('x',encoding='utf-8') as log:
            argv=[sys.executable,'-B','-m','scripts.reproduction.bo_pool_refresh_20261028.replay']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(p['resource_caps']['GPU_index']),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            process=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(OUT/'model_process.json',{'pid':process.pid,'argv':argv,'started_unix':start,'GPU_wall_cap_seconds':86400})
            while process.poll() is None:
                elapsed=time.time()-start
                if elapsed>=86400:raise TimeoutError('model_process_total_wall24h')
                try:
                    members=[psutil.Process(process.pid)]+psutil.Process(process.pid).children(recursive=True)
                    rss=sum(v.memory_info().rss for v in members if v.is_running())/2**30
                except psutil.NoSuchProcess:
                    if process.poll() is not None:break
                    raise
                peak_rss=max(peak_rss,rss)
                if rss>p['resource_caps']['host_RSS_GiB']:raise MemoryError('host_RSS_cap')
                if time.time()-last_sample>=5:
                    last_sample=time.time();owned={v.pid for v in members};gpu=0.
                    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
                    for line in raw.strip().splitlines():
                        fields=line.split(',')
                        if len(fields)==2 and fields[0].strip().isdigit() and int(fields[0]) in owned:gpu+=float(fields[1].strip())/1024
                    peak_gpu=max(peak_gpu,gpu)
                    if gpu>p['resource_caps']['GPU_process_GiB']:raise MemoryError('complete_GPU_process_cap')
                    value={'time_unix':time.time(),'model_wall_seconds':elapsed,'current_RSS_GiB':rss,'peak_tree_RSS_GiB':peak_rss,
                      'current_NVML_GiB':gpu,'peak_GPU_process_NVML_GiB':peak_gpu}
                    resources.append(value);write(OUT/'resources_active.json',value)
                time.sleep(1)
            if process.returncode!=0:
                failure='model_stage_exit_'+str(process.returncode)
                gate=read(OUT/'precheck_budget_gate.json') if (OUT/'precheck_budget_gate.json').exists() else None
                if gate and not gate['passed']:failure='two_seed_precheck_projected_budget_exceeds24h'
                write(OUT/'model_failure.json',{'reason':failure,'return_code':process.returncode,
                  'stdout_tail':(OUT/'model_stdout.log').read_text(encoding='utf-8')[-12000:]})
    except BaseException as exc:
        failure=repr(exc)
        if process and process.poll() is None:
            import signal
            os.killpg(process.pid,signal.SIGTERM);process.wait()
        write(OUT/'execution_exception.json',{'reason':failure,'traceback':traceback.format_exc()})
    finally:
        write(OUT/'model_stage_cost.json',{'wall_seconds':time.time()-start,'peak_tree_RSS_GiB':peak_rss,'peak_GPU_process_NVML_GiB':peak_gpu,
          'samples':resources,'failure':failure,'measurement':'single model process including startup, model load, selection, KB, feedback and final evaluation'})
    from .audit import audit_all
    from .analysis import summarize
    complete=audit_all()
    status='DONE_FINITE_POOL_DEVELOPMENT' if complete and failure is None else 'NOT_COMPLETE'
    write(OUT/'stage_scope.json',{'status':status,'failure':failure,'complete_seeds':sum((OUT/'seeds'/str(s)/'COMPLETE.json').exists() for s in p['seeds']),
      'expected_seeds':30,'true_new_GBSA_calculations':0,'automatic_confirmation':False})
    summarize(status)
    if status!='DONE_FINITE_POOL_DEVELOPMENT':
        write(OUT/'NOT_COMPLETE.json',{'status':status,'reason':failure});raise RuntimeError(failure or 'incomplete_saved_array_audit')
    import pandas as pd
    rows=[]
    for seed in p['seeds']:
        for arm in p['arms']:
            v=read(OUT/'seeds'/str(seed)/arm/'final.json');rows.append({'seed':seed,'arm':arm,'discovery_regret':v['discovery_regret'],'holdout_spearman':v['holdout']['spearman']})
    pd.DataFrame(rows).to_csv(a.output,index=False)
    write(OUT/'DONE.json',{'status':status,'seeds':30,'arms':5,'final_outputs':150,'additional_audit_model_calls':0})
