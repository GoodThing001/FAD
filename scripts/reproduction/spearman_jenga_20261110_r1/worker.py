"""One serial GPU worker with durable attempt accounting and saved fitted state."""
import argparse
from collections import Counter
import gc
from pathlib import Path
import time
import numpy as np
import psutil
from .protocol import ARMS,CAPS,CFG,FINAL_SEED,OUT,load_data,read,write
from scripts.reproduction.spearman_gain_20261109_r1.protocol import metrics
from scripts.reproduction.spearman_gain_20261109_r1.worker import runtime_setup
from scripts.reproduction.spearman_pb_localrank_20261109_r1.adapters import TabPFN,verify_assets
from scripts.reproduction.spearman_pb_localrank_20261109_r1.protocol import encode_features


class Ledger:
    def __init__(self,account,limits,deadline):
        self.path=OUT/f'calls_{account}.json'
        self.counts=Counter(read(self.path) if self.path.exists() else {})
        self.limits,self.deadline=limits,deadline

    def add(self,**counts):
        assert time.time()<self.deadline,'Cumulative time limit'
        for key,value in counts.items():
            assert self.counts[key]+value<=self.limits[key], 'Call limit '+key
        self.counts.update(counts)
        self.save()

    def save(self):
        write(self.path,dict(self.counts))


def synthetic_data(plan):
    n,m=plan['synthetic_training_rows'],max(plan['query_sizes'])
    rng=np.random.default_rng(plan['synthetic_seed'])
    code=rng.integers(0,4,size=(n+2*m,12),dtype=np.uint8)
    code[:n,-1]%=3
    code[n:,-1]=3
    truth=-35+np.sin(np.arange(len(code))*.17)+code[:,6]*.3
    train=np.arange(n)
    test=np.arange(n,n+m)
    spec=dict(phase='preflight',task='synthetic',seed=plan['synthetic_seed'],
              model_seed=FINAL_SEED,train=train.tolist(),test=test.tolist())
    queries={f'query_{size}':test[:size] for size in plan['query_sizes']}
    queries.update(single=test[:1],changed=np.arange(n+m,n+2*m))
    ids=np.asarray([f'synthetic_{i}' for i in range(len(code))])
    return code,truth,ids,spec,queries


def timed_cuda(torch,func):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=time.perf_counter()
    a.record()
    result=func()
    b.record()
    b.synchronize()
    return result,dict(wall_seconds=time.perf_counter()-start,CUDA_seconds=a.elapsed_time(b)/1000)


def unit(torch,plan,ledger,spec,arm,codes,truth,ids,queries):
    from .models import SequenceGP
    path=OUT/'units'/spec['phase']/spec['task']/str(spec['seed'])/arm
    path.mkdir(parents=True,exist_ok=False)
    write(path/'attempt.json',dict(spec,arm=arm,started_unix=time.time()))
    write(OUT/'progress.json',dict(phase=spec['phase'],task=spec['task'],seed=spec['seed'],arm=arm,
                                 counts=dict(ledger.counts),time_unix=time.time()))
    train=np.asarray(spec['train'])
    synthetic=spec['phase']=='preflight'
    start,cpu=time.perf_counter(),time.process_time()
    cost=dict(status='FAILED',fit=None,queries={})
    adapter=None
    torch.cuda.reset_peak_memory_stats()
    try:
        if arm=='P_B':
            ledger.add(pfn_context=1)
            adapter=TabPFN(plan,torch,FINAL_SEED,path,12)
            enc_start=time.perf_counter()
            encoded=encode_features(codes[train],arm)
            cost['input_encoding_seconds']=time.perf_counter()-enc_start
            _,cost['fit']=timed_cuda(torch,lambda:adapter.fit(encoded,truth[train]))
            cost['fit'].update(adapter.timings)
            versions=lambda:adapter.parameter_versions
        else:
            ledger.add(kernel_fit=1)
            steps=plan['synthetic_kernel_steps'] if synthetic else plan['kernel_steps']
            adapter,cost['fit']=timed_cuda(torch,lambda:SequenceGP(codes[train],truth[train],arm,steps,ledger))
            write(path/'kernel.json',adapter.record())
            frozen=adapter.snapshot()
            np.savez_compressed(path/'fitted_arrays.npz',**frozen)
            versions=lambda:[p._version for p in adapter.kernel.parameters()]
        before=versions()
        predictions={}
        for name,rows in queries.items():
            q=path/name if synthetic else path
            q.mkdir(exist_ok=True)
            if arm!='P_B' and synthetic:
                np.savez_compressed(q/'state_before.npz',**adapter.snapshot())
            ledger.add(outer_predict=1)
            if arm=='P_B':
                enc_start=time.perf_counter()
                encoded_query=encode_features(codes[rows],arm)
                enc_time=time.perf_counter()-enc_start
                ledger.add(pfn_predict=1,pfn_view=8)
                pred,timing=adapter.predict_recorded(encoded_query,q/'native')
                timing['query_encoding_seconds']=enc_time
            else:
                pred,timing=timed_cuda(torch,lambda:adapter.predict(codes[rows]))
                after=adapter.snapshot()
                differences=[key for key in frozen if not np.array_equal(frozen[key],after[key],equal_nan=True)]
                write(q/'state_differences.json',dict(training_state_isolated=not differences,paths=differences))
                if synthetic:
                    np.savez_compressed(q/'state_after.npz',**after)
                assert not differences, differences
            assert versions()==before
            assert pred.shape==(len(rows),) and np.isfinite(pred).all(),'Outer prediction'
            saved=time.perf_counter()
            np.savez_compressed(q/'predictions.npz',train=train,test=rows,test_ids=ids[rows],
                                truth=truth[rows],prediction=pred)
            cost['queries'][name]=dict(timing,save_seconds=time.perf_counter()-saved,rows=len(rows))
            predictions[name]=pred
        if synthetic:
            largest=predictions[f'query_{max(plan["query_sizes"])}']
            write(path/'acceptance.json',dict(status='PASS',state_stable=True,
                batch_single_difference=float(abs(largest[0]-predictions['single'][0])),
                modified_query_difference=float(np.mean(abs(largest-predictions['changed']))),
                unseen_C12_position=139,queries=list(queries),final_predictions_finite=True))
            result=None
        else:
            test=np.asarray(spec['test'])
            result=metrics(truth[test],predictions['test'],ids[test])
            assert result['spearman'] is not None
        cost['status']='COMPLETE'
    except BaseException as error:
        write(path/'failure.json',dict(error=repr(error),counts=dict(ledger.counts)))
        raise
    finally:
        if arm=='P_B' and adapter is not None:
            adapter.cleanup()
        torch.cuda.synchronize()
        cost.update(wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    process_RSS_bytes=psutil.Process().memory_info().rss)
        ledger.save()
        write(path/'cost.json',cost)
    write(path/'complete.json',dict(spec,arm=arm,metrics=result,cost=cost))
    del adapter
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('schedule',type=Path)
    args=parser.parse_args()
    work,plan=read(args.schedule),read(CFG/'frozen_plan.json')
    start,cpu=time.perf_counter(),time.process_time()
    ledger=Ledger(work['account'],work.get('caps',CAPS),work['deadline'])
    torch,resources=runtime_setup(plan)
    write(OUT/'resources'/f'{args.schedule.stem}.json',resources)
    arms=work['arms']
    if 'P_B' in arms:
        verify_assets(plan)
    if work['account']=='preflight':
        codes,truth,ids,spec,queries=synthetic_data(plan)
        np.savez_compressed(OUT/'synthetic_inputs.npz',codes=codes,truth=truth,ids=ids)
        for arm in arms:
            unit(torch,plan,ledger,spec,arm,codes,truth,ids,queries)
    else:
        frame,codes=load_data()
        truth,ids=frame.gbsa.to_numpy(),frame.candidate_id.to_numpy(dtype=str)
        for spec in work['splits']:
            for arm in arms:
                unit(torch,plan,ledger,spec,arm,codes,truth,ids,{'test':np.asarray(spec['test'])})
    write(OUT/'worker_costs'/f'{args.schedule.stem}.json',dict(
        body_wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        full_process_CPU_seconds=time.process_time(),status='COMPLETE'))


if __name__=='__main__':
    main()
