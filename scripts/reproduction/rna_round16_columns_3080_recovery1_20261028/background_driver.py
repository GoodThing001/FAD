"""Finite Windows background matrix with resource caps and unit checkpoints."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
import psutil
from scripts.reproduction.rna_round16_columns_3080_recovery1_20261028.common import ROOT,OUT,CFG,write


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    admission=json.loads((OUT/'reuse_admission.json').read_text(encoding='utf-8'));assert admission['status']=='PASS_ACCEPTED_RESULT_REUSE' and admission['accepted_outputs']==95451
    limits=json.loads((CFG/'recovery_limits.json').read_text(encoding='utf-8'))
    p=json.loads((CFG/'background_frozen.json').read_text(encoding='utf-8'));start=time.time();p['deadline_unix']=limits['original_deadline_unix'];p['initial_worker_ledgers']=limits['initial_worker_ledgers'];write(CFG/'background_active.json',p)
    folder=OUT/'background';assert folder.exists();processes=[];logs=[];peak_rss=limits['initial_peaks']['peak_combined_RSS_GiB'];peak_gpu=limits['initial_peaks']['peak_device_used_GiB'];last_sample=0
    try:
        for shard in range(p['workers']):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
            log=open(folder/f'worker{shard}.log','x',encoding='utf-8');logs.append(log)
            processes.append(subprocess.Popen([sys.executable,'-B','-m','scripts.reproduction.rna_round16_columns_3080_recovery1_20261028.background_worker','--shard',str(shard)],
              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW))
        write(folder/'processes.json',{'pids':[p.pid for p in processes],'workers':p['workers'],'start_unix':limits['original_start_unix'],'recovery_start_unix':start,'deadline_unix':p['deadline_unix']})
        while any(proc.poll() is None for proc in processes):
            assert time.time()<p['deadline_unix'],'background_wall_boundary'
            if any(proc.poll() not in [None,0] for proc in processes):raise RuntimeError('background_shard_failed_no_retry')
            rss=0
            for member in [psutil.Process()]+psutil.Process().children(recursive=True):
                try:rss+=member.memory_info().rss
                except psutil.NoSuchProcess:pass
            peak_rss=max(peak_rss,rss/2**30);assert rss<=20*2**30,'background_host_cap'
            if time.time()-last_sample>=5:
                last_sample=time.time();used=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())/1024
                peak_gpu=max(peak_gpu,used);assert used<=11.,'background_device_cap'
                write(folder/'resources.json',{'wall_seconds':time.time()-limits['original_start_unix'],'recovery_wall_seconds':time.time()-start,'peak_combined_RSS_GiB':peak_rss,'peak_device_used_GiB':peak_gpu,
                  'memory_includes_windows_venv_redirector_descendants':True,'per_process_NVML_memory_GiB':None,'per_process_memory_source':'worker Torch allocated/reserved records; WDDM process NVML unavailable'})
            time.sleep(.5)
        assert all(proc.returncode==0 for proc in processes)
        assert len(list((folder/'seeds').glob('*/COMPLETE.json')))==60
        from scripts.reproduction.rna_round16_columns_3080_recovery1_20261028.summarize import summarize
        terminal=[json.loads((folder/f'worker{i}_DONE.json').read_text(encoding='utf-8'))['ledger'] for i in range(p['workers'])]
        ledger={k:sum(v[k] for v in terminal) for k in terminal[0]}
        assert ledger['accepted']==299700 and ledger['contexts_attempted']<=299700 and ledger['predicts_attempted']<=299700 and ledger['views_charged']<=2397600
        write(OUT/'cumulative_call_ledger.json',{'status':'COMPLETE_CUMULATIVE_ACCOUNTING','counters':ledger,'initial_worker_ledgers':limits['initial_worker_ledgers'],'failed_attempts_retained':True,'deadline_unix':p['deadline_unix'],'technical_calls_separate':p['technical_calls_separate']})
        summarize(p)
        write(folder/'COMPLETE.json',{'status':'COMPLETE_AUDITED_COLUMN_SUBSET','prediction_outputs':299700,'original_full_round_complete':False,'wall_seconds':time.time()-limits['original_start_unix'],'recovery_wall_seconds':time.time()-start})
        Path(a.output).write_text('status\nCOMPLETE_AUDITED_COLUMN_SUBSET\n',encoding='utf-8')
    except BaseException as exc:
        for proc in processes:
            if proc.poll() is None:proc.kill()
        write(folder/'FAILED.json',{'status':'NOT_COMPLETE','error':repr(exc),'traceback':traceback.format_exc(),'wall_seconds':time.time()-limits['original_start_unix'],'recovery_wall_seconds':time.time()-start});raise
    finally:
        for log in logs:log.close()


if __name__=='__main__':main()
