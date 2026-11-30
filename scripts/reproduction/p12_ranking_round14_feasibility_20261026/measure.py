"""Execute only the authorized synthetic feasibility cells, without retries."""
from __future__ import annotations

import argparse, importlib.metadata, json, os, signal, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[3]
TAG='p12_ranking_round14_feasibility_20261026'
CFG=ROOT/'configs/experiments'/TAG
sys.path.insert(0,str(ROOT))
from scripts.reproduction.p12_ranking_round14_feasibility_20261026.training_draft import select_inner


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def close_arrays(a,b,exact=False):
    assert a.files==b.files
    return all(np.array_equal(a[k],b[k]) if exact else np.allclose(a[k],b[k],atol=1e-5,rtol=1e-5) for k in a.files)


def static_selection_checks():
    records=[{'grid_index':g,'fold':f,'status':'COMPLETE','spearman':[.1,.2,.3,.3][g]+(f-1)*.01}
             for g in range(4) for f in range(3)]
    selected,means=select_inner(records)
    assert selected==2
    rejected=[]
    variants=[records[:-1],[dict(r,status='FAILED') if i==0 else r for i,r in enumerate(records)],
              [dict(r,spearman=float('nan')) if i==0 else r for i,r in enumerate(records)]]
    for rows in variants:
        try:select_inner(rows)
        except ValueError:rejected.append(True)
        else:raise AssertionError('incomplete inner selection accepted')
    return {'selected':selected,'means':means,'tie_rule_earliest':True,
            'missing_failed_nonfinite_rejected':rejected,'extra_model_fits':0}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    out=ROOT/a.log_dir;out.mkdir(parents=True,exist_ok=True)
    limits=json.loads((CFG/'limits.json').read_text())
    ledger={'status':'RUNNING','attempted_fits':0,'attempted_predicts':0,'loss_process_attempts':0,
            'GPU_model_process_wall_seconds':0.,'actions':[],'TabICL_contexts':0,'tree_fits':0,'encoder_calls':0,
            'host_process_tree_peak_RSS_GiB':0.,'task_start_unix':limits['task_start_unix']}
    write(out/'ledger.json',ledger)
    try:
        if time.time()>=limits['task_deadline_unix']:raise TimeoutError('task deadline before execution')
        locked=json.loads((CFG/'environment_lock.json').read_text())
        packages={k:importlib.metadata.version(k) for k in locked['packages']}
        assert packages==locked['packages'],'frozen environment changed'
        write(out/'environment.json',{'executable':sys.executable,'python':sys.version,'packages':packages,
              'environment_modified':False,'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),
              'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
              'OMP_NUM_THREADS':os.environ.get('OMP_NUM_THREADS')})
        codes=np.random.default_rng(202610261401).integers(0,4,size=(2004,12))
        labels=np.random.default_rng(202610261402).standard_normal(2004)
        x=np.eye(4,dtype=np.float32)[codes].reshape(2004,48)
        np.savez(out/'synthetic_inputs.npz',codes=codes,x=x,y=labels)
        write(out/'synthetic_input_rule.json',{'codes':'default_rng(202610261401).integers(0,4,(2004,12))',
              'labels':'default_rng(202610261402).standard_normal(2004)',
              'training_rows':[0,1603],'query_rows':[1603,2004],'alphabet':'ACGU','single_query_global_index':1603,
              'changed_query':'all401 rows, first site code rotated +1 modulo4; other11 sites identical',
              'true_data_read_for_training_or_scoring':False,'real_split_generated':False,'synthetic_scores_computed':False})
        write(out/'selection_checks.json',static_selection_checks())

        def action(mode,name,state=None,query=None):
            allowed=limits['GPU_model_process_wall_seconds_max']-ledger['GPU_model_process_wall_seconds']
            remaining=limits['task_deadline_unix']-time.time()
            timeout=min(allowed,remaining)
            if timeout<=0:raise TimeoutError('cumulative time budget')
            if mode=='fit':
                assert ledger['attempted_fits']<4
                ledger['attempted_fits']+=1
            elif mode=='predict':
                assert ledger['attempted_predicts']<12
                ledger['attempted_predicts']+=1
            else:
                assert ledger['loss_process_attempts']==0
                ledger['loss_process_attempts']+=1
            row={'name':name,'mode':mode,'status':'ATTEMPTED','start_unix':time.time()}
            ledger['actions'].append(row);write(out/'ledger.json',ledger)
            argv=[sys.executable,'-m','scripts.reproduction.'+TAG+'.worker','--mode',mode,
                  '--out',str(out/name),'--inputs',str(out/'synthetic_inputs.npz'),'--limits',str(CFG/'limits.json')]
            if mode=='fit':argv.extend(['--name',name])
            if state:argv.extend(['--state',str(out/state),'--query',query])
            started=time.perf_counter()
            with (out/(name+'.log')).open('x') as log:
                process=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    while True:
                        elapsed=time.perf_counter()-started
                        if elapsed>=timeout:raise TimeoutError('model-process cumulative or whole-task time cap')
                        processes=[psutil.Process(),psutil.Process(os.getppid())]
                        try:processes += [psutil.Process(process.pid)]+psutil.Process(process.pid).children(recursive=True)
                        except psutil.NoSuchProcess:pass
                        rss=0
                        for item in processes:
                            try:rss+=item.memory_info().rss
                            except psutil.NoSuchProcess:pass
                        ledger['host_process_tree_peak_RSS_GiB']=max(ledger['host_process_tree_peak_RSS_GiB'],rss/2**30)
                        if rss>16*2**30:raise MemoryError('task process-tree RSS cap')
                        try:rc=process.wait(timeout=.25);break
                        except subprocess.TimeoutExpired:continue
                except BaseException:
                    os.killpg(process.pid,signal.SIGKILL);process.wait();raise
                finally:
                    row['full_process_wall_seconds']=time.perf_counter()-started
                    ledger['GPU_model_process_wall_seconds']+=row['full_process_wall_seconds']
                    row['returncode']=process.returncode
                    row['status']='COMPLETE' if process.returncode==0 else 'FAILED'
                    write(out/'ledger.json',ledger)
            if rc!=0:raise RuntimeError('failed model action: '+name)
            result=json.loads((out/name/'result.json').read_text())
            assert result['status']=='COMPLETE'
            return result

        action('loss','loss_checks')
        for name in ['M_primary','R_primary','M_repeat','R_repeat']:
            result=action('fit',name)
            assert result['updates']==1200 and result['training_forwards']==1200 and result['sequence_exposures']==153600
            if name=='R_primary':
                assert close_arrays(np.load(out/'M_primary/initial_parameters.npz'),np.load(out/'R_primary/initial_parameters.npz'),True)
                m=np.load(out/'M_primary/training_arrays.npz');r=np.load(out/'R_primary/training_arrays.npz')
                assert np.array_equal(m['schedule'],r['schedule'])
                assert np.array_equal(m['dropout_cuda_rng'],r['dropout_cuda_rng'])
            if name.endswith('repeat'):
                base=name[0]+'_primary'
                assert close_arrays(np.load(out/base/'final_parameters.npz'),np.load(out/name/'final_parameters.npz'))
                aa=np.load(out/base/'training_arrays.npz');bb=np.load(out/name/'training_arrays.npz')
                assert np.array_equal(aa['schedule'],bb['schedule']) and np.array_equal(aa['dropout_cuda_rng'],bb['dropout_cuda_rng'])
        for name in ['M_primary','R_primary','M_repeat','R_repeat']:
            for query in ['query401','single','changed401']:
                action('predict',name+'_'+query,name,query)
                if name.endswith('repeat'):
                    base=name[0]+'_primary_'+query
                    aa=np.load(out/base/'prediction.npz');bb=np.load(out/(name+'_'+query)/'prediction.npz')
                    assert np.allclose(aa['prediction'],bb['prediction'],atol=1e-5,rtol=1e-5)
        counts={key:0 for key in ['training_forwards','training_exposures','inference_forwards','loss_autograd_attempts']}
        for item in out.glob('*/counts.json'):
            current=json.loads(item.read_text())
            for key in counts:counts[key]+=current[key]
        assert counts=={'training_forwards':4800,'training_exposures':614400,'inference_forwards':12,'loss_autograd_attempts':8}
        ledger.update(status='COMPLETE_SYNTHETIC_MEASUREMENT',actual_counts=counts,
                      task_elapsed_seconds=time.time()-limits['task_start_unix'])
        write(out/'ledger.json',ledger)
        Path(a.output).write_text('status,fits,predicts,training_forwards,loss_autograd\nCOMPLETE_SYNTHETIC_MEASUREMENT,4,12,4800,8\n')
        print(json.dumps(ledger,indent=2),flush=True)
    except BaseException as exc:
        ledger.update(status='STOPPED_FAILED',failure_type=type(exc).__name__,failure=str(exc),traceback=traceback.format_exc())
        write(out/'ledger.json',ledger)
        raise


if __name__=='__main__':main()
