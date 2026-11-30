"""Serial cold processes and their full lifecycle CPU, wall and resource costs."""
import os,subprocess,time,signal,psutil
from .common import ROOT,CFG,OUT,read,write
def run_action(spec):
    plan=read(CFG/'frozen_plan.json');limits=read(CFG/'limits.json');folder=OUT/'actions'/spec['id'];logs=OUT/'action_logs';logs.mkdir(exist_ok=True)
    assert (folder/'request.json').exists() and not (folder/'worker_start.json').exists()
    argv=[plan['executables'][spec['arm']],'-B','-m','scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.worker','--action',spec['id']]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['physical_GPU_index']),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',TABPFN_DISABLE_TELEMETRY='1')
    initial=read(OUT/'call_ledger.json')
    if initial['GPU_seconds']>=limits['GPU_stage_cap_seconds'] or time.time()>=limits['original_deadline_unix']:raise TimeoutError('time_cap_before_model_start')
    start=time.time();peakrss=None;peakgpu=None;samples=[];stop=None
    with (logs/(spec['id']+'.log')).open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                pid,status,usage=os.wait4(process.pid,os.WNOHANG)
                if pid:process.returncode=os.waitstatus_to_exitcode(status);break
                spent=read(OUT/'call_ledger.json')['GPU_seconds']+time.time()-start
                if spent>=limits['GPU_stage_cap_seconds'] or time.time()>=limits['original_deadline_unix']:raise TimeoutError('frozen_time_cap')
                try:tree=[psutil.Process(process.pid)]+psutil.Process(process.pid).children(recursive=True);rss=sum(p.memory_info().rss for p in tree)/2**30
                except psutil.NoSuchProcess:continue
                peakrss=rss if peakrss is None else max(peakrss,rss)
                if rss>limits['host_tree_RSS_cap_GiB']:raise MemoryError('process_tree_RSS_cap')
                ids={p.pid for p in tree};raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True);gpu=sum(float(line.split(',')[1].strip())/1024 for line in raw.strip().splitlines() if line.split(',')[0].strip().isdigit() and int(line.split(',')[0].strip()) in ids)
                peakgpu=gpu if peakgpu is None else max(peakgpu,gpu)
                if gpu>limits['GPU_process_cap_GiB']:raise MemoryError('GPU_process_cap')
                samples.append({'time_unix':time.time(),'tree_RSS_GiB':rss,'GPU_process_GiB':gpu});write(OUT/'active_action.json',dict(spec,PID=process.pid,elapsed_seconds=time.time()-start,RSS_GiB=rss,GPU_process_GiB=gpu));time.sleep(1)
        except BaseException as exc:
            stop=repr(exc);os.killpg(process.pid,signal.SIGTERM);_,status,usage=os.wait4(process.pid,0);process.returncode=os.waitstatus_to_exitcode(status)
    finish=time.time();ledger=read(OUT/'call_ledger.json');ledger['GPU_seconds']+=finish-start;write(OUT/'call_ledger.json',ledger)
    local=read(folder/'local_call_ledger.json') if (folder/'local_call_ledger.json').exists() else {k:ledger.get(k,0)-initial.get(k,0) for k in initial if k not in ['GPU_seconds','active_action']};value=dict(spec,started_unix=start,finished_unix=finish,full_process_wall_seconds=finish-start,full_child_CPU_seconds=usage.ru_utime+usage.ru_stime,peak_child_RSS_GiB=usage.ru_maxrss/2**20,peak_tree_RSS_GiB_sampled=peakrss,peak_GPU_process_GiB_sampled=peakgpu,return_code=process.returncode,resource_stop=stop,calls=local,expected_predicts=len(spec['predict_kinds']),hardware=plan['admitted_hardware'],resource_samples=samples,argv=argv,scope='fresh process start through imports,weight loading,request,fit,scheduled predictions,recording,cleanup and exit; OS file cache not cleared')
    write(folder/'physical_process_cost.json',value)
    with (OUT/'physical_actions.jsonl').open('a') as f:
        import json
        f.write(json.dumps({k:v for k,v in value.items() if k not in ['resource_samples','argv']})+'\n')
    if process.returncode or stop:raise RuntimeError('model_worker_failed:'+spec['id'])
    assert (folder/'COMPLETE.json').exists();return value
