"""Runner-owned two-GPU batch with shared memory, time and failure boundaries."""
import argparse,ctypes,json,hashlib,os,signal,subprocess,sys,time,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_round16_24h_r1_20261027.formal_fixed import OUT,DEV,CFG,write
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.process_accounting import ProcessInfo


def memory_handles():
    lib=ctypes.CDLL('libnvidia-ml.so.1');assert lib.nvmlInit_v2()==0;handles=[]
    for index in [0,1]:
        handle=ctypes.c_void_p();assert lib.nvmlDeviceGetHandleByIndex_v2(index,ctypes.byref(handle))==0;handles.append(handle)
    return lib,handles


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    p=json.loads((CFG/'formal_plan.json').read_text(encoding='utf-8'));DEV.mkdir(exist_ok=False)
    required=[OUT/'recipes.csv',OUT/'groups.json',ROOT/p['feature_cache'],ROOT/p['weight_path'],ROOT/p['source_path']/'src/tabicl/__init__.py']
    assert all(path.is_file() for path in required),'24h_required_input_manifest'
    active=json.loads((ROOT/'data/active_dataset.json').read_text(encoding='utf-8'))
    assert active['dataset_id']=='fad_latest_20261021'
    assert hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()==active['sha256'].upper()
    start=time.time();p['started_unix']=start
    assert start<p['model_phase_deadline_unix']<p['deadline_unix']
    write(CFG/'formal_plan_active.json',p);write(DEV/'stage_clock.json',{'start_unix':start,'deadline_unix':p['deadline_unix'],'model_process_wall_cap_seconds':p['model_process_wall_cap_seconds']})
    processes=[];logs=[];peak_gpu=[0.,0.];peak_rss=0.;lib,handles=memory_handles()
    try:
        for shard in [0,1]:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(shard),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',R16_WORKER_START_UNIX=str(time.time()))
            stream=open(DEV/f'gpu{shard}.log','x');logs.append(stream)
            processes.append(subprocess.Popen([sys.executable,'-m','scripts.reproduction.rna_round16_24h_r1_20261027.formal_fixed','--shard',str(shard)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True))
        write(DEV/'processes.json',{'GPU_processes':[{'physical_gpu':i,'pid':proc.pid} for i,proc in enumerate(processes)],'single_model_process_per_gpu':True})
        last=time.perf_counter();model_wall=0.;last_saved=0.
        while any(proc.poll() is None for proc in processes):
            now=time.time();tick=time.perf_counter();alive=sum(proc.poll() is None for proc in processes);model_wall+=(tick-last)*alive;last=tick
            if now>p['model_phase_deadline_unix'] or model_wall>p['model_process_wall_cap_seconds']:raise TimeoutError('24h_model_phase_boundary')
            rss=psutil.Process().memory_info().rss
            for proc in processes:
                try:rss+=psutil.Process(proc.pid).memory_info().rss
                except psutil.NoSuchProcess:pass
            peak_rss=max(peak_rss,rss/2**30)
            if rss>48*2**30:raise MemoryError('combined_host_48GiB')
            for i,proc in enumerate(processes):
                count=ctypes.c_uint(256);arr=(ProcessInfo*256)()
                assert lib.nvmlDeviceGetComputeRunningProcesses_v3(handles[i],ctypes.byref(count),arr)==0
                used=next((arr[j].usedGpuMemory for j in range(count.value) if arr[j].pid==proc.pid),None)
                if used is not None:
                    peak_gpu[i]=max(peak_gpu[i],used/2**30)
                    if used>28*2**30:raise MemoryError('GPU_process_28GiB_'+str(i))
                if proc.poll() not in [None,0]:raise RuntimeError('fixed_shard_failed_'+str(i))
            if now-last_saved>=30:
                write(DEV/'resources_active.json',{'elapsed_wall_seconds':now-start,'summed_model_process_wall_seconds':model_wall,'peak_GPU_GiB':peak_gpu,'combined_host_peak_GiB':peak_rss,'active_GPU_processes':alive});last_saved=now
            time.sleep(.05)
        assert all(proc.returncode==0 for proc in processes)
        write(DEV/'fixed_matrix_completion.json',{'status':'COMPLETE_FIXED_MATRIX','wall_seconds':time.time()-start,'model_process_wall_seconds':model_wall,'peak_GPU_GiB':peak_gpu,'combined_host_peak_GiB':peak_rss})
        result=subprocess.run([sys.executable,'-m','scripts.reproduction.rna_round16_24h_r1_20261027.finalize'],cwd=ROOT)
        if result.returncode:raise RuntimeError('finalize_stage_incomplete')
        Path(a.output).write_text('status\nPARTIAL_ADAPTATION_RESOURCE_FAILURE\n',encoding='utf-8');return 4
    except BaseException as exc:
        for proc in processes:
            if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
        for proc in processes:
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        write(DEV/'FAILED.json',{'status':'NOT_COMPLETE','reason':repr(exc),'traceback':traceback.format_exc(),'elapsed_wall_seconds':time.time()-start,'peak_GPU_GiB':peak_gpu,'combined_host_peak_GiB':peak_rss})
        raise
    finally:
        for stream in logs:stream.close()


if __name__=='__main__':sys.exit(main())
