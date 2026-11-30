"""Serial execution and evidence for every scheduled model unit."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time

import numpy as np
import psutil

from .protocol import ARMS, CAPS, CFG, FINAL_SEED, OUT, POSITIONS, load_data, read, write
from scripts.reproduction.spearman_gain_20261109_r1.protocol import metrics
from scripts.reproduction.spearman_gain_20261109_r1.worker import runtime_setup
from scripts.reproduction.spearman_pb_localrank_20261109_r1.adapters import TabPFN, verify_assets
from scripts.reproduction.spearman_pb_localrank_20261109_r1.protocol import encode_features


class Ledger:
    def __init__(self, phase, limits, deadline):
        self.deadline = deadline
        self.limits = limits
        self.path = OUT/f'calls_{phase}.json'
        self.counts = Counter(read(self.path) if self.path.exists() else {})

    def add(self, **counts):
        if time.time() >= self.deadline:
            raise RuntimeError('Cumulative time limit')
        for key, value in counts.items():
            if key in self.limits and self.counts[key]+value>self.limits[key]:
                raise RuntimeError('Call limit '+key)
        self.counts.update(counts)
        if not any(key.startswith('rna_') and ('batch' in key or 'rows' in key) for key in counts):
            self.save()

    def save(self):
        write(self.path, dict(self.counts))


def synthetic_data(plan):
    n = plan['synthetic_training_rows']
    m = max(plan['query_sizes'])
    rng = np.random.default_rng(2026110919)
    code = rng.integers(0,4,size=(n+m*2,12),dtype=np.uint8)
    code[:n,-1] %= 3
    code[n:,-1] = 3
    alphabet = np.asarray(list('ACGU'))
    sequences = []
    for row in alphabet[code]:
        sequence = list(plan['reference']['reference_sequence'])
        for position, base in zip(POSITIONS,row):
            sequence[position-1] = base
        sequences.append(''.join(sequence))
    truth = -35+np.sin(np.arange(len(code))*.17)+code[:,6]*.3
    train = np.arange(n)
    f,v = np.split(rng.permutation(train),[int(.8*n)])
    test = np.arange(n,n+m)
    spec = dict(phase='preflight',task='synthetic',seed=2026110919,train=train.tolist(),
                test=test.tolist(),F=f.tolist(),V=v.tolist())
    queries = {f'query_{size}':test[:size] for size in plan['query_sizes']}
    queries.update(single=test[:1],changed=np.arange(n+m,n+2*m))
    ids = np.asarray([f'synthetic_{i}' for i in range(len(code))])
    return code, truth, ids, sequences, spec, queries


def timed_cuda(torch, func):
    a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    a.record()
    value = func()
    b.record()
    b.synchronize()
    return value,dict(wall_seconds=time.perf_counter()-start,CUDA_seconds=a.elapsed_time(b)/1000)


def unit(torch, plan, ledger, spec, arm, codes, truth, ids, sequences, cache_pool, queries):
    from .models import RNACache, SequenceGP, fit_rna, rna_predict

    path = OUT/'units'/spec['phase']/spec['task']/str(spec['seed'])/arm
    path.mkdir(parents=True,exist_ok=False)
    write(path/'attempt.json',dict(spec,arm=arm,started_unix=time.time()))
    write(OUT/'progress.json',dict(phase=spec['phase'],task=spec['task'],seed=spec['seed'],arm=arm,
                                  counts=dict(ledger.counts),time_unix=time.time()))
    train = np.asarray(spec['train'])
    stage = spec['phase']
    synthetic = stage=='preflight'
    started,cpu = time.perf_counter(),time.process_time()
    cost = {'status':'FAILED','fit':None,'queries':{},'cache':None}
    adapter = None
    torch.cuda.reset_peak_memory_stats()
    try:
        if arm=='P_B':
            adapter = TabPFN(plan,torch,FINAL_SEED,path,12)
            ledger.add(pfn_context=1)
            _,cost['fit'] = timed_cuda(torch,lambda:adapter.fit(encode_features(codes[train],arm),truth[train]))
            cost['fit'].update(adapter.timings)
            versions = lambda: adapter.parameter_versions
        elif arm.startswith('K_'):
            steps = plan['synthetic_kernel_steps'] if synthetic else plan['kernel_steps']
            adapter,cost['fit'] = timed_cuda(torch,lambda:SequenceGP(codes[train],truth[train],
                                          arm=='K_SHARED',steps,ledger))
            write(path/'kernel.json',adapter.record())
            versions = lambda: [p._version for p in adapter.kernel.parameters()]
        else:
            random = arm=='S_RANDOM'
            used = np.arange(len(codes))
            if stage=='repeat':
                used = np.unique(np.concatenate([train,*queries.values()]))
            lookup = np.full(len(codes),-1,dtype=int)
            lookup[used] = np.arange(len(used))
            compact = dict(spec,**{k:lookup[spec[k]].tolist() for k in ('train','F','V')})
            if random not in cache_pool:
                folder = path/'cold_cache' if stage=='repeat' else OUT/'cache'/('synthetic' if synthetic else 'fixed_inputs')
                folder.mkdir(parents=True,exist_ok=True)
                cache_pool[random] = RNACache([sequences[i] for i in used],random,folder,ledger,
                                              frozen_only=arm=='S_FROZEN')
                cost['cache'] = cache_pool[random].cache_cost
            cache = cache_pool[random]
            fitted,cost['fit'] = timed_cuda(torch,lambda:fit_rna(cache,codes[used],truth[used],compact,arm,
                plan['synthetic_epoch_cap'] if synthetic else plan['rna_epoch_cap'],ledger,path))
            model,hidden,x,mean,scale,history = fitted
            write(path/'training.json',history)
            versions = lambda: [p._version for p in model.parameters()]
        before = versions()
        predictions = {}
        for name, rows in queries.items():
            q = path/name if synthetic else path
            q.mkdir(exist_ok=True)
            ledger.add(outer_predict=1)
            if arm=='P_B':
                ledger.add(pfn_predict=1,pfn_view=8)
                pred,timing = adapter.predict_recorded(encode_features(codes[rows],arm),q/'native')
            elif arm.startswith('K_'):
                pred,timing = timed_cuda(torch,lambda:adapter.predict(codes[rows]))
            else:
                pred,timing = timed_cuda(torch,lambda:rna_predict(model,hidden,x,lookup[rows],ledger,'query'))
                pred = pred*scale+mean
            assert versions()==before
            assert pred.shape==(len(rows),) and np.isfinite(pred).all(), 'Outer predictions'
            saved = time.perf_counter()
            np.savez_compressed(q/'predictions.npz',train=train,test=rows,test_ids=ids[rows],
                                truth=truth[rows],prediction=pred)
            cost['queries'][name] = dict(timing,save_seconds=time.perf_counter()-saved,rows=len(rows))
            predictions[name] = pred
        if synthetic:
            largest = predictions[f'query_{max(plan["query_sizes"])}']
            write(path/'acceptance.json',dict(status='PASS',state_stable=True,
                 batch_single_difference=float(abs(largest[0]-predictions['single'][0])),
                 modified_query_difference=float(np.mean(abs(largest-predictions['changed']))),
                 unseen_C12_at_position=139,queries=list(queries)))
            result = None
        else:
            test = np.asarray(spec['test'])
            result = metrics(truth[test],predictions['test'],ids[test])
            assert result['spearman'] is not None
        cost['status'] = 'COMPLETE'
    except BaseException as error:
        write(path/'failure.json',dict(error=repr(error),counts=dict(ledger.counts)))
        raise
    finally:
        if arm=='P_B' and adapter is not None:
            adapter.cleanup()
        torch.cuda.synchronize()
        cost.update(wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    process_RSS_bytes=psutil.Process().memory_info().rss)
        ledger.save()
        write(path/'cost.json',cost)
    write(path/'complete.json',dict(spec,arm=arm,metrics=result,cost=cost))
    if stage=='repeat' and arm.startswith('S_'):
        # The frozen tensor cache is reproducible from the weight and exact recorded rows.
        for item in (path/'cold_cache').glob('*.npy'):
            item.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('schedule',type=Path)
    args = parser.parse_args()
    work = read(args.schedule)
    plan = read(CFG/'frozen_plan.json')
    ledger = Ledger(work['account'],work.get('caps',CAPS),work['deadline'])
    torch, resources = runtime_setup(plan)
    write(OUT/'resources'/f'{args.schedule.stem}.json', resources)
    arms = work['arms']
    if 'P_B' in arms:
        verify_assets(plan)
    cache = {}
    if work['account']=='preflight':
        codes, truth, ids, sequences, spec, queries = synthetic_data(plan)
        for arm in arms:
            unit(torch,plan,ledger,spec,arm,codes,truth,ids,sequences,cache,queries)
    else:
        frame,codes = load_data()
        truth, ids = frame.gbsa.to_numpy(),frame.candidate_id.to_numpy(dtype=str)
        sequences = frame.Sequence.tolist()
        for arm in arms:
            for spec in work['splits']:
                unit(torch,plan,ledger,spec,arm,codes,truth,ids,sequences,cache,
                     {'test':np.asarray(spec['test'])})
        gc.collect()


if __name__=='__main__':
    main()
