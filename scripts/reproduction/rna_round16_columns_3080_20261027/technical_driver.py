"""Four bounded calls select feasible serial or parallel execution on the 3080."""
import argparse,json,os,subprocess,sys,time,traceback
import numpy as np
import psutil
from .common import ROOT,OUT,write,plan


def launch(case):
    log=open(OUT/'technical'/(case+'.log'),'x',encoding='utf-8')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
    p=subprocess.Popen([sys.executable,'-B','-m','scripts.reproduction.rna_round16_columns_3080_20261027.technical_worker','--case',case],
        cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    return p,log


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    folder=OUT/'technical';folder.mkdir(exist_ok=False);start=time.time();processes=[];logs=[];peak_rss=0.;peak_gpu=0.;gpu_last=0
    def poll():
        nonlocal peak_rss,peak_gpu,gpu_last
        assert time.time()-start<=900,'technical_15min_boundary'
        rss=psutil.Process().memory_info().rss
        for process in processes:
            if process.poll() not in [None,0]:raise RuntimeError('technical_worker_failed')
            try:rss+=psutil.Process(process.pid).memory_info().rss
            except psutil.NoSuchProcess:pass
        peak_rss=max(peak_rss,rss/2**30);assert rss<=20*2**30,'technical_host_cap'
        if time.time()-gpu_last>=3:
            gpu_last=time.time()
            used=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())/1024
            peak_gpu=max(peak_gpu,used);assert used<=11.,'technical_device_cap'
        time.sleep(.1)
    try:
        assert (OUT/'environment_ready.json').exists() or (OUT/'environment_local_wheel/ready.json').exists()
        for case in ['serial_P','serial_single']:
            process,log=launch(case);processes.append(process);logs.append(log)
            while process.poll() is None:poll()
            poll()
        pair=[]
        for case in ['parallel_P','parallel_single']:
            process,log=launch(case);processes.append(process);logs.append(log);pair.append(process)
        while not all((folder/(case+'_ready.json')).exists() for case in ['parallel_P','parallel_single']):poll()
        parallel_start=time.perf_counter();write(folder/'parallel_go.json',{'time_unix':time.time()})
        while any(process.poll() is None for process in pair):poll()
        poll();parallel_wall=time.perf_counter()-parallel_start
        comparisons={}
        for case,other in [('parallel_P','serial_P'),('parallel_single','serial_single')]:
            x=np.load(folder/(case+'.npz'));y=np.load(folder/(other+'.npz'))
            for key in ['prediction','raw_views']:assert np.allclose(x[key],y[key],atol=1e-5,rtol=1e-5),'parallel_equivalence'
            comparisons[case]=float(np.max(abs(x['prediction']-y['prediction'])))
        reference=ROOT/'reports/rna_feature_adaptation_round16_20261027/widths/P_chunk/prediction.npz'
        old=np.load(reference)['prediction'];new=np.load(folder/'serial_P.npz')['prediction']
        assert np.allclose(old,new,atol=1e-5,rtol=1e-5),'5090_3080_equivalence'
        results={case:json.loads((folder/(case+'_result.json')).read_text(encoding='utf-8')) for case in ['serial_P','serial_single','parallel_P','parallel_single']}
        serial_seconds=sum(results[case]['cost']['total_seconds'] for case in ['serial_P','serial_single'])
        workers=2 if parallel_wall<=serial_seconds/1.1 else 1
        ledger={key:sum(json.loads(path.read_text(encoding='utf-8'))[key] for path in folder.glob('*_ledger.json')) for key in ['model_loads_attempted','model_loads_completed','contexts_attempted','contexts_completed','predicts_attempted','predicts_completed','views_charged','views_completed']}
        assert ledger['model_loads_attempted']==ledger['model_loads_completed']==4
        assert ledger['contexts_attempted']==ledger['contexts_completed']==ledger['predicts_attempted']==ledger['predicts_completed']==4
        assert ledger['views_completed']==ledger['views_charged']==32
        write(folder/'decision.json',{'status':'PASS_BOUNDED_TECHNICAL','workers':workers,'max_gpu_GiB':peak_gpu,'combined_peak_RSS_GiB':peak_rss,
          'parallel_pair_seconds':parallel_wall,'serial_pair_seconds':serial_seconds,'parallel_speedup':serial_seconds/parallel_wall,
          'cross_hardware_max_difference':float(np.max(abs(old-new))),'parallel_differences':comparisons,'ledger':ledger,
          'wall_seconds':time.time()-start,'results':results,'scientific_performance_evaluated':False})
        from .freeze import freeze
        freeze(workers,results,parallel_wall)
        Path(a.output).write_text('status\nPASS_BOUNDED_TECHNICAL\n',encoding='utf-8')
    except BaseException as exc:
        for process in processes:
            if process.poll() is None:process.kill()
        write(folder/'FAILED.json',{'status':'TECHNICAL_FAILED','error':repr(exc),'traceback':traceback.format_exc(),'wall_seconds':time.time()-start});raise
    finally:
        for log in logs:log.close()


if __name__=='__main__':main()
