"""Serial paired regression, local dinucleotide, and training-rank comparison."""
import argparse
import gc
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import time

import numpy as np
import psutil

from .protocol import CFG, OUT, ROOT, ARMS, read, write, load_data, encode_features, train_target, inverse_rank
from .adapters import TabPFN, verify_assets
from scripts.reproduction.spearman_gain_20261109_r1.worker import runtime_setup
from scripts.reproduction.spearman_gain_20261109_r1.protocol import metrics

CAPS = dict(contexts=273, predictions=279, views=2232)


class Ledger:
    def __init__(self, plan):
        self.plan = plan
        self.path = OUT/'call_ledger.json'
        self.value = read(self.path) if self.path.exists() else dict(
            contexts=0, predictions=0, views=0, contexts_completed=0,
            predictions_completed=0, views_completed=0, model_wall_seconds=0.,
            CPU_seconds=0., action_count=0)

    def check(self):
        if time.time() >= self.plan['deadline_unix']:
            raise RuntimeError('active_execution_deadline')
        if self.value['model_wall_seconds'] >= self.plan['model_stage_seconds']:
            raise RuntimeError('cumulative_model_stage_budget')
        budget_path = OUT/'controller_budget.json'
        if budget_path.exists():
            budget = read(budget_path)
            total = budget['completed_process_seconds']+time.time()-budget['active_process_start_unix']
            if total >= self.plan['model_stage_seconds']:
                raise RuntimeError('inclusive_model_process_budget')
        proc = psutil.Process()
        if sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)]) > 24*2**30:
            raise RuntimeError('worker_process_tree_RSS')

    def charge(self, **increments):
        self.check()
        for key, value in increments.items():
            if key in CAPS and self.value[key]+value > CAPS[key]:
                raise RuntimeError('call_budget_'+key)
        for key, value in increments.items():
            self.value[key] = self.value.get(key, 0)+value
        write(self.path, self.value)

    def record(self, action):
        self.value['action_count'] += 1
        self.value['model_wall_seconds'] += action['wall_seconds']
        self.value['CPU_seconds'] += action['cpu_seconds']
        action['id'] = self.value['action_count']
        with (OUT/'actions.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(action, ensure_ascii=False, allow_nan=False)+'\n')
        write(self.path, self.value)
        return action['id']


def target_record(y, target, arm):
    unique = np.unique(y)
    return dict(arm=arm, target='training_midpercentile' if arm=='P_B_RANK' else 'original_gbsa',
        rule='(average_rank(y_train)-0.5)/n_train' if arm=='P_B_RANK' else 'identity',
        training_rows=len(y), original_mean=float(np.mean(y)), original_std=float(np.std(y)),
        target_mean=float(np.mean(target)), target_std=float(np.std(target)),
        inverse_rule='linear interpolation of distinct training percentile/GBSA knots; endpoint clipping; error metrics only',
        inverse_gbsa_knots=unique.tolist() if arm=='P_B_RANK' else None,
        inverse_percentile_knots=[float(target[np.flatnonzero(y==v)[0]]) for v in unique] if arm=='P_B_RANK' else None,
        score_rule='raw native prediction; ascending scores denote smaller GBSA',
        query_labels_used=False)


def evaluate(truth, score, original_prediction, ids):
    result = metrics(truth, score, ids)
    result['MAE'] = float(np.abs(truth-original_prediction).mean())
    result['RMSE'] = float(np.sqrt(np.mean((truth-original_prediction)**2)))
    return result


def run_context(ledger, plan, torch, spec, arm, codes, truth, ids, synthetic=False):
    root = OUT/'preflight'/arm if synthetic else OUT/'units'/spec['phase']/spec['task']/str(spec['seed'])/arm
    if root.exists():
        raise RuntimeError('existing_attempt_preserved:'+str(root))
    root.mkdir(parents=True)
    tr, te = np.asarray(spec['train'], dtype=int), np.asarray(spec['test'], dtype=int)
    assert len(tr)==len(set(tr)) and len(te)==len(set(te)) and not set(tr)&set(te)
    start, cpu = time.perf_counter(), time.process_time()
    cost = dict(kind='synthetic_context' if synthetic else 'development_context',
        status='FAILED', folder=root.relative_to(ROOT).as_posix(), started_unix=time.time(),
        phase=spec['phase'], task=spec['task'], seed=int(spec['seed']), arm=arm,
        charged_contexts=0, charged_predictions=0, charged_views=0,
        encoding_seconds=None, target_transform_seconds=None, context_seconds=None,
        context_CUDA_seconds=None, weight_initialize_seconds=None,
        input_and_dataset_preprocessing_seconds=None, predict_seconds=None,
        prediction_record_total_seconds=None, save_seconds=None, verification_seconds=None,
        cleanup_seconds=None, cold_end_to_end_seconds=None,
        timing_relation='unit wall includes all internal stages; do not add parent and children')
    runtime = None
    records = []
    write(root/'attempt.json', dict(spec, arm=arm, model_seed=20261030))
    torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.perf_counter()
        xtr, xquery = encode_features(codes[tr], arm), encode_features(codes[te], arm)
        cost['encoding_seconds'] = time.perf_counter()-t0
        t0 = time.perf_counter()
        ytr = truth[tr].copy()
        target = train_target(ytr, arm)
        transform = target_record(ytr, target, arm)
        cost['target_transform_seconds'] = time.perf_counter()-t0
        write(root/'target_transform.json', transform)
        np.savez_compressed(root/'training_inputs.npz', train=tr, train_ids=ids[tr],
            features=xtr.astype(str), truth=ytr, target=target)
        runtime = TabPFN(plan, torch, 20261030, root, xtr.shape[1])
        ledger.charge(contexts=1)
        cost['charged_contexts'] = 1
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        first.record()
        runtime.fit(xtr, target)
        last.record()
        torch.cuda.synchronize()
        cost['context_seconds'] = time.perf_counter()-t0
        cost['context_CUDA_seconds'] = first.elapsed_time(last)/1000
        cost.update({key:runtime.timings[key] for key in ('weight_initialize_seconds','input_and_dataset_preprocessing_seconds')})
        ledger.charge(contexts_completed=1)
        queries = [('batch', xquery, te)]
        if synthetic:
            changed = codes[te].copy()
            changed[:, 6] = (changed[:, 6]+1)%4
            changed[:, 11] = 3
            queries += [('single', xquery[:1], te[:1]), ('changed', encode_features(changed, arm), te)]
        for name, query, query_rows in queries:
            ledger.charge(predictions=1, views=8)
            cost['charged_predictions'] += 1
            cost['charged_views'] += 8
            query_root = root/name if synthetic else root
            query_root.mkdir(exist_ok=True)
            prediction, timing = runtime.predict_recorded(query, query_root/'native')
            native = np.load(query_root/'native'/'prediction.npz')
            raw_views = native['view_means'].copy()
            t0 = time.perf_counter()
            original = inverse_rank(prediction, ytr) if arm=='P_B_RANK' else prediction.copy()
            assert prediction.shape==(len(query_rows),) and raw_views.shape==(8,len(query_rows))
            assert np.isfinite(prediction).all() and np.isfinite(raw_views).all() and np.isfinite(original).all()
            result = evaluate(truth[query_rows], prediction, original, ids[query_rows]) if len(query_rows)>1 else None
            verification = time.perf_counter()-t0
            t0 = time.perf_counter()
            np.savez_compressed(query_root/'predictions.npz', train=tr, test=query_rows,
                test_ids=ids[query_rows], truth=truth[query_rows], prediction=prediction,
                original_scale_prediction=original, raw_views=raw_views, train_truth=ytr,
                train_target=target, train_features=xtr.astype(str), query_features=query.astype(str))
            save_seconds = time.perf_counter()-t0
            record = dict(query=name, rows=len(query_rows), metrics=result,
                          save_seconds=save_seconds, verification_seconds=verification, **timing)
            write(query_root/'query_cost.json', record)
            records.append(record)
            ledger.charge(predictions_completed=1, views_completed=8)
        if synthetic:
            batch = np.load(root/'batch'/'predictions.npz')['prediction']
            single = np.load(root/'single'/'predictions.npz')['prediction'][0]
            write(root/'synthetic_acceptance.json', dict(status='PASS', contexts=1, predictions=3,
                views=24, training_rows=len(tr), query_rows=len(te), width=xtr.shape[1],
                query_single_absolute_difference=float(abs(single-batch[0])),
                query_single_relative_difference=float(abs(single-batch[0])/max(abs(batch[0]),1e-20)),
                comparison='measured native query-batch sensitivity; no equality requirement',
                unseen_category_query_present=any(not set(xquery[:,j])<=set(xtr[:,j]) for j in range(xtr.shape[1])),
                state_isolation='all three native CPU/GPU state comparisons and training-prefix checks PASS'))
        cost['predict_seconds'] = sum(row['model_predict_seconds'] for row in records)
        cost['cuda_seconds'] = sum(row['model_predict_CUDA_seconds'] for row in records)
        cost['prediction_record_total_seconds'] = sum(row['prediction_record_total_seconds'] for row in records)
        cost['save_seconds'] = sum(row['save_seconds'] for row in records)
        cost['verification_seconds'] = sum(row['verification_seconds'] for row in records)
        cost['queries'] = records
        t0 = time.perf_counter()
        runtime.cleanup()
        cost['cleanup_seconds'] = time.perf_counter()-t0
        runtime = None
        cost['status'] = 'COMPLETE'
    except BaseException as error:
        write(root/'failure.json', dict(status='NOT_COMPLETE', error=repr(error), calls=ledger.value))
        raise
    finally:
        if runtime is not None:
            try:
                runtime.cleanup()
            except BaseException as close_error:
                write(root/'cleanup_failure.json', dict(error=repr(close_error)))
        cost.update(wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), RSS_bytes=psutil.Process().memory_info().rss)
        if cost['peak_reserved_bytes']>25*2**30:
            cost['status'] = 'FAILED'
        action_id = ledger.record(cost)
        write(root/'cost.json', cost)
        if cost['status']=='COMPLETE':
            write(root/'complete.json', dict(spec, arm=arm, logical_cost=cost,
                physical_action_ids=[action_id], views=cost['charged_views'],
                metrics=records[0]['metrics'], model_seed=20261030))
    assert cost['status']=='COMPLETE', 'resource_stop'
    ledger.check()


def run(schedule, synthetic=False):
    plan = read(CFG/'frozen_plan.json')
    ledger = Ledger(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    started, cpu = time.perf_counter(), time.process_time()
    torch, resources = runtime_setup(plan)
    assets = verify_assets(plan)
    initialization = dict(kind='runtime_initialization', status='COMPLETE', started_unix=time.time(),
        wall_seconds=time.perf_counter()-started, cpu_seconds=time.process_time()-cpu, cuda_seconds=None)
    ledger.record(initialization)
    write(OUT/'resources'/f'PFN_{os.getpid()}.json', dict(resources, assets=assets,
        packages={key:metadata.version(key) for key in ('numpy','pandas','scipy','scikit-learn','tabpfn')},
        initialization=initialization))
    if synthetic:
        rng = np.random.default_rng(2026110911)
        code = rng.integers(0,4,size=(3171,12),dtype=np.uint8)
        code[:2503,11] %= 3
        code[2503:,11] = 3
        y = -35+np.sin(np.arange(len(code))*.17)+code[:,6]*.3
        ids = np.asarray([f'synthetic_{i:04d}' for i in range(len(code))])
        spec = dict(phase='preflight', task='synthetic', seed=2026110911,
                    train=list(range(2503)), test=list(range(2503,3171)), model_seed=20261030)
        for arm in ARMS:
            run_context(ledger,plan,torch,spec,arm,code,y,ids,synthetic=True)
        write(OUT/'synthetic_acceptance.json', dict(status='PASS', contexts=3,predictions=9,views=72,
                                                  arms=list(ARMS), new_real_label_queries=0))
        return
    started, cpu = time.perf_counter(), time.process_time()
    frame, code = load_data()
    ids = frame['candidate_id'].to_numpy(dtype=str)
    y = frame['gbsa'].to_numpy(dtype=float)
    ledger.record(dict(kind='input_loading', status='COMPLETE', started_unix=time.time(),
        wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,cuda_seconds=None))
    for spec in schedule:
        for arm in ARMS:
            ledger.check()
            write(OUT/'progress.json', dict(status='RUNNING', phase=spec['phase'], task=spec['task'],
                seed=spec['seed'], arm=arm, time_unix=time.time(), contexts=ledger.value['contexts'],
                predictions=ledger.value['predictions'], views=ledger.value['views']))
            run_context(ledger,plan,torch,spec,arm,code,y,ids)
        gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--schedule',type=Path)
    parser.add_argument('--synthetic',action='store_true')
    args = parser.parse_args()
    run(read(args.schedule) if args.schedule else [], args.synthetic)


if __name__=='__main__':
    main()
