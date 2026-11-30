"""Serial frozen model execution with train-only nested model selection."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import psutil

from .protocol import CFG, OUT, ROOT, CANDIDATES, load_data, read
from .models import relation_features, fit_predict_ridge, fit_predict_rank
from scripts.reproduction.spearman_gain_20261109_r1.worker import TabICL, TabPFN, runtime_setup
from scripts.reproduction.spearman_gain_20261109_r1.protocol import metrics


def convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


CAPS = dict(contexts=1952, predictions=1952, views=15616, cpu_fits=5810)


class Ledger:
    def __init__(self, plan):
        self.plan = plan
        self.path = OUT/'call_ledger.json'
        self.value = read(self.path) if self.path.exists() else dict(
            contexts=0, predictions=0, views=0, cpu_fits=0,
            model_wall_seconds=0., CPU_seconds=0., action_count=0)

    def check(self):
        if time.time() > self.plan['deadline_unix']:
            raise RuntimeError('active_execution_deadline')
        if self.value['model_wall_seconds'] >= 86400:
            raise RuntimeError('cumulative_model_wall_budget')
        budget_path=OUT/'controller_budget.json'
        if budget_path.exists():
            budget=read(budget_path)
            if budget['completed_process_seconds']+time.time()-budget['active_process_start_unix']>=86400:
                raise RuntimeError('inclusive_process_model_budget')
        rss = psutil.Process().memory_info().rss
        if rss > 24*2**30:
            raise RuntimeError('worker_RSS_limit')

    def charge(self, **counts):
        self.check()
        for key, n in counts.items():
            if key in CAPS and self.value[key]+n > CAPS[key]:
                raise RuntimeError('call_budget_'+key)
        for key, n in counts.items():
            self.value[key] = self.value.get(key, 0)+n
        save(self.path, self.value)

    def record(self, record):
        self.value['action_count'] += 1
        self.value['model_wall_seconds'] += record['wall_seconds']
        self.value['CPU_seconds'] += record['cpu_seconds']
        record['id'] = self.value['action_count']
        with (OUT/'actions.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, default=convert, allow_nan=False)+'\n')
        save(self.path, self.value)
        return record['id']


def training_snapshot(runtime):
    model=runtime.model
    arrays={}
    def copied(value):
        if hasattr(value,'detach'):
            value=value.detach().cpu().numpy()
        return np.asarray(value).copy()
    if isinstance(runtime,TabPFN):
        from tabpfn.preprocessing.datamodel import FeatureModality
        encoder=model.ordinal_encoder_.named_transformers_['encoder']
        summary=dict(mean=float(model.y_train_mean_),scale=float(model.y_train_std_),
                     categories=[v.tolist() for v in encoder.categories_],
                     categorical_indices=model.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL),
                     n_estimators=model.n_estimators_,precision=str(model.forced_inference_dtype_))
        for i,member in enumerate(model.executor_.ensemble_members):
            arrays[f'X_train_{i}']=copied(member.X_train)
            arrays[f'y_train_{i}']=copied(member.y_train)
    else:
        summary=dict(mean=model.y_scaler_.mean_.tolist(),scale=model.y_scaler_.scale_.tolist(),
                     active_width=model.ensemble_generator_.X_.shape[1])
        arrays['X_train']=copied(model.ensemble_generator_.X_)
    return summary,arrays


def fit_cpu(ledger, folder, x, y, query, value, seed, rank=False):
    folder.mkdir(parents=True, exist_ok=False)
    ledger.charge(cpu_fits=1)
    start, cpu = time.perf_counter(), time.process_time()
    action = dict(kind='cpu_rank' if rank else 'cpu_ridge', folder=str(folder.relative_to(ROOT)),
                  started_unix=time.time(), status='FAILED', charged_cpu_fits=1)
    try:
        prediction, state = (fit_predict_rank(x, y, query, value, seed) if rank else
                             fit_predict_ridge(x, y, query, value))
        save(folder/'state.json', state)
        np.savez_compressed(folder/'prediction.npz', prediction=prediction)
        if rank and not state['optimizer']['success']:
            raise RuntimeError('rank_optimizer_not_converged')
        action['status'] = 'COMPLETE'
        return prediction, state
    except BaseException as error:
        save(folder/'failure.json', dict(error=repr(error)))
        raise
    finally:
        action.update(wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                      cuda_seconds=None, RSS_bytes=psutil.Process().memory_info().rss)
        ledger.record(action)
        save(folder/'cost.json', action)


def gpu_unit(ledger, runtime, torch, folder, xtr, ytr, xquery, train, test, ids, truth, seed, spec):
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/'attempt.json', dict(spec, train=train, test=test, model_seed=seed))
    start, cpu = time.perf_counter(), time.process_time()
    cost = dict(kind='gpu_context_predict', started_unix=time.time(), status='FAILED',
                folder=str(folder.relative_to(ROOT)), context_seconds=None, predict_seconds=None,
                cuda_seconds=None, cold_end_to_end_seconds=None,
                charged_contexts=0, charged_predictions=0, charged_views=0)
    torch.cuda.reset_peak_memory_stats()
    try:
        ledger.charge(contexts=1)
        cost['charged_contexts']=1
        t0=time.perf_counter()
        runtime.fit(xtr, ytr, int(seed))
        torch.cuda.synchronize()
        cost['context_seconds'] = time.perf_counter()-t0
        before,before_arrays = training_snapshot(runtime)
        save(folder/'training_state_before.json', before)
        np.savez_compressed(folder/'training_arrays_before.npz',**before_arrays)
        ledger.charge(predictions=1, views=8)
        cost.update(charged_predictions=1,charged_views=8)
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0=time.perf_counter()
        first.record()
        with torch.inference_mode():
            pred, raw = runtime.predict(xquery)
        last.record()
        torch.cuda.synchronize()
        cost['predict_seconds'] = time.perf_counter()-t0
        cost['cuda_seconds'] = first.elapsed_time(last)/1000
        after,after_arrays = training_snapshot(runtime)
        save(folder/'training_state_after.json', after)
        np.savez_compressed(folder/'training_arrays_after.npz',**after_arrays)
        assert before == after, 'training_statistics_changed'
        assert before_arrays.keys()==after_arrays.keys()
        for key,a in before_arrays.items():
            b=after_arrays[key]
            assert a.shape==b.shape and a.dtype==b.dtype
            assert (np.array_equal(a,b,equal_nan=True) if a.dtype.kind in 'fc' else np.array_equal(a,b)), 'training_array_changed:'+key
        assert pred.shape == (len(test),) and raw.shape == (8, len(test))
        assert np.isfinite(pred).all() and np.isfinite(raw).all()
        assert np.allclose(raw.mean(0), pred, atol=1e-5, rtol=1e-5)
        t0=time.perf_counter()
        np.savez_compressed(folder/'predictions.npz', train=train, test=test, test_ids=ids,
                            truth=truth, prediction=pred, raw_views=raw)
        cost['save_seconds'] = time.perf_counter()-t0
        cost['status']='COMPLETE'
        return pred
    except BaseException as error:
        save(folder/'failure.json', dict(error=repr(error), call_ledger=ledger.value))
        raise
    finally:
        cost.update(wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    RSS_bytes=psutil.Process().memory_info().rss)
        if cost['peak_reserved_bytes']>25*2**30:
            cost['status']='FAILED'
        action_id=ledger.record(cost)
        save(folder/'cost.json', cost)
        if cost['status']=='COMPLETE':
            save(folder/'complete.json', dict(spec, state=deepcopy(runtime.statistics),
                 logical_cost=cost, physical_action_ids=[action_id], views=8))
        runtime.cleanup()
        ledger.check()


def base_folder(spec):
    return OUT/'units'/spec['phase']/spec['task']/str(spec['seed'])


def grid_model(ledger, spec, arm, x, y, ids):
    folder=base_folder(spec)/arm
    if (folder/'complete.json').exists():
        return
    if folder.exists():
        raise RuntimeError('previous_attempt_not_retriable:'+str(folder))
    folder.mkdir(parents=True)
    save(folder/'attempt.json',spec)
    start=time.perf_counter()
    rank=arm=='RANK_BX540'
    grid=[.001,.01,.1] if rank else [1.,10.,100.]
    tuning=[]
    for value in grid:
        scores=[]
        for k, split in enumerate(spec['inner']):
            tr=np.asarray(split['train']); te=np.asarray(split['test'])
            f=folder/'tuning'/str(value)/str(k)
            prediction,state=fit_cpu(ledger,f,x[tr],y[tr],x[te],value,split['seed'],rank)
            selected=np.isin(te,split['score_indices'])
            assert selected.sum()>=2
            score=metrics(y[te[selected]], prediction[selected], ids[te[selected]])['spearman']
            save(f/'partition.json',dict(split, score=score))
            scores.append(score)
        tuning.append(dict(value=value, mean_spearman=float(np.mean(scores)), folds=scores))
    best=max(v['mean_spearman'] for v in tuning)
    chosen=max(v['value'] for v in tuning if v['mean_spearman']>=best-1e-12)
    save(folder/'selection.json',dict(grid=tuning,chosen=chosen,tie_rule='larger_regularization'))
    tr,te=np.asarray(spec['train']),np.asarray(spec['test'])
    prediction,state=fit_cpu(ledger,folder/'fit',x[tr],y[tr],x[te],chosen,20261030,rank)
    np.savez_compressed(folder/'predictions.npz',train=tr,test=te,test_ids=ids[te],truth=y[te],prediction=prediction)
    cost=dict(wall_seconds=time.perf_counter()-start, cold_end_to_end_seconds=None,
              includes='inner_three_fold_selection_final_fit_predict_and_records')
    save(folder/'complete.json',dict(arm=arm,phase=spec['phase'],task=spec['task'],seed=spec['seed'],
         state=state,logical_cost=cost,chosen=chosen,physical_action_ids=[]))


def residual_model(ledger, runtime, torch, spec, codes, x, y, ids):
    folder=base_folder(spec)/'RES_BX540'
    if (folder/'complete.json').exists():
        return
    if folder.exists():
        raise RuntimeError('previous_attempt_not_retriable:'+str(folder))
    folder.mkdir(parents=True)
    save(folder/'attempt.json',spec)
    start=time.perf_counter()
    tr,te=np.asarray(spec['train']),np.asarray(spec['test'])
    oof=np.full(len(y),np.nan)
    for k,inner in enumerate(spec['inner']):
        a,b=np.asarray(inner['train']),np.asarray(inner['test'])
        assert not set(a)&set(b) and not set(np.r_[a,b])&set(te)
        pred=gpu_unit(ledger,runtime,torch,folder/'OOF'/str(k),codes[a],y[a],codes[b],a,b,
                      ids[b],y[b],inner['seed'],dict(phase=spec['phase'],task=spec['task'],seed=spec['seed'],arm='P_B_OOF'))
        assert np.isnan(oof[b]).all()
        oof[b]=pred
    assert np.isfinite(oof[tr]).all()
    residual=y[tr]-oof[tr]
    correction,state=fit_cpu(ledger,folder/'fit',x[tr],residual,x[te],100.,20261030)
    baseline=np.load(base_folder(spec)/'P_B'/'predictions.npz')['prediction']
    prediction=baseline+.5*correction
    np.savez_compressed(folder/'predictions.npz',train=tr,test=te,test_ids=ids[te],truth=y[te],
                        prediction=prediction,baseline=baseline,correction=correction,
                        oof_train_prediction=oof[tr],residual=residual,shrinkage=.5)
    base_cost=read(base_folder(spec)/'P_B'/'cost.json')['wall_seconds']
    cost=dict(wall_seconds=time.perf_counter()-start+base_cost,base_context_predict_seconds=base_cost,
              cold_end_to_end_seconds=None,shared_P_B_included_once_for_standalone=True)
    save(folder/'complete.json',dict(phase=spec['phase'],task=spec['task'],seed=spec['seed'],
         arm='RES_BX540',state=state,logical_cost=cost,physical_action_ids=[]))


def run(schedule, family, synthetic=False):
    plan=read(CFG/'frozen_plan.json')
    ledger=Ledger(plan)
    torch,resources=runtime_setup(plan)
    start,cpu=time.perf_counter(),time.process_time()
    runtime=(TabICL if family=='ICL' else TabPFN)(plan,torch)
    init_cost=dict(kind='runtime_initialization',family=family,status='COMPLETE',started_unix=time.time(),
                   wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,cuda_seconds=None)
    ledger.record(init_cost)
    save(OUT/'resources'/f'{family}_{os.getpid()}.json',dict(resources, startup=runtime.startup,init_cost=init_cost))
    if synthetic:
        rng=np.random.default_rng(2026110911)
        code=rng.integers(0,4,(3694,12),dtype=np.uint8)
        x=np.array(list('ACGU'))[code] if family=='PFN' else np.eye(4,dtype=np.float32)[code].reshape(-1,48)
        y=np.sin(np.arange(2724)*.17)-30
        gpu_unit(ledger,runtime,torch,OUT/'preflight'/family,x[:2724],y,x[2724:],np.arange(2724),
                 np.arange(2724,3694),np.array([str(i) for i in range(970)]),np.zeros(970),20261030,
                 dict(phase='preflight',arm=family,synthetic=True))
        return
    frame,code=load_data()
    ids=frame['candidate_id'].to_numpy(dtype=str)
    y=frame['gbsa'].to_numpy(dtype=float)
    x=np.array(list('ACGU'))[code] if family=='PFN' else np.eye(4,dtype=np.float32)[code].reshape(-1,48)
    relation={m:relation_features(code,m) for m in ('B225','BX540')} if family=='PFN' else {}
    for spec in schedule:
        ledger.check()
        save(OUT/'progress.json',dict(status='RUNNING',family=family,phase=spec['phase'],
             task=spec['task'],seed=spec['seed'],time_unix=time.time()))
        tr,te=np.asarray(spec['train']),np.asarray(spec['test'])
        arm='P_B' if family=='PFN' else 'T_B'
        folder=base_folder(spec)/arm
        if not (folder/'complete.json').exists():
            gpu_unit(ledger,runtime,torch,folder,x[tr],y[tr],x[te],tr,te,ids[te],y[te],20261030,
                     dict(phase=spec['phase'],task=spec['task'],seed=spec['seed'],arm=arm))
        if family=='PFN':
            for candidate in spec['candidates']:
                if candidate=='RES_BX540':
                    residual_model(ledger,runtime,torch,spec,x,relation['BX540'],y,ids)
                else:
                    mode='B225' if candidate=='R_B225' else 'BX540'
                    grid_model(ledger,spec,candidate,relation[mode],y,ids)
        gc.collect()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--schedule',type=Path)
    parser.add_argument('--family',choices=['ICL','PFN'],required=True)
    parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args()
    run(read(args.schedule) if args.schedule else [],args.family,args.synthetic)


if __name__=='__main__':
    main()
