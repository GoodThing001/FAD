"""Evaluate the frozen surrogate on consolidated sources and matched replays."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TAG = 'group5_final_20261129'
OUT = ROOT / 'reports' / TAG


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def metrics(y, p, ids):
    y, p, ids = np.asarray(y), np.asarray(p), np.asarray(ids).astype(str)
    k, batch = int(np.ceil(len(y) / 10)), min(20, len(y))
    true_order, pred_order = np.lexsort((ids, y)), np.lexsort((ids, p))
    hits = len(set(true_order[:k]) & set(pred_order[:batch]))
    return dict(spearman=float(pearsonr(rankdata(y), rankdata(p)).statistic),
        pearson=float(pearsonr(y, p).statistic), kendall_tau=float(kendalltau(y, p).statistic),
        MAE=float(mean_absolute_error(y, p)), RMSE=float(np.sqrt(mean_squared_error(y, p))),
        R2=float(r2_score(y, p)),
        top10_recall=len(set(true_order[:k]) & set(pred_order[:k])) / k,
        hits20=hits, precision20=hits / batch, enrichment20=(hits / batch) / (k / len(y)),
        random_expected_hits20=batch * k / len(y),
        best10_regret=float(y[pred_order[:min(10, len(y))]].min() - y.min()),
        top20_true_gbsa_mean=float(y[pred_order[:batch]].mean()))


def load_inputs():
    table = pd.read_csv(ROOT / 'data/prepared/fad_5744_group5_20261129/dataset.csv')
    assert len(table) == table.Sequence.nunique() == table.candidate_id.nunique() == 5744
    study = ROOT / 'reports/spearman055_20261110'
    arrays = []
    for file in [study / 'pooled3383_20261113/features.npz', study / 'group5_20261123/features/group5_mj.npz']:
        with np.load(file, allow_pickle=False) as z:
            arrays.append(dict(ids=z['candidate_id'].astype(str), codes=z['codes'], extra=z['extra']))
    feature_ids = np.concatenate([a['ids'] for a in arrays])
    codes = np.vstack([a['codes'] for a in arrays])
    extra = np.vstack([a['extra'] for a in arrays]).astype(float)
    assert len(feature_ids) == len(set(feature_ids)) == len(table)
    lookup = {v: i for i, v in enumerate(feature_ids)}
    order = np.asarray([lookup[v] for v in table.candidate_id])
    codes, extra = codes[order], extra[order]
    expected = np.asarray([[list('ACGU').index(s[p - 1]) for p in [115,116,117,118,119,133,134,135,136,137,138,139]] for s in table.Sequence])
    assert np.array_equal(codes, expected) and extra.shape == (5744, 2) and np.isfinite(extra).all()
    return table, codes, extra


def make_splits(table, codes):
    sources = table.source.to_numpy(str)
    old = np.flatnonzero(sources != 'G5')
    g5 = np.flatnonzero(sources == 'G5')
    tasks = []
    for seed in range(112900001, 112900101):
        train, rest = train_test_split(old, test_size=.30, random_state=seed, stratify=sources[old])
        valid, test = train_test_split(rest, test_size=.5, random_state=seed + 100000, stratify=sources[rest])
        context = np.sort(np.concatenate([train, valid]))
        tasks.extend([dict(task='pooled_bridge', seed=seed, arm='base_3383', train=context, test=test),
                      dict(task='pooled_bridge', seed=seed, arm='plus_G5', train=np.concatenate([context, g5]), test=test)])
    for seed in range(112901001, 112901101):
        train, test = train_test_split(np.arange(len(table)), test_size=.15, random_state=seed, stratify=sources)
        tasks.append(dict(task='all_sources', seed=seed, arm='full_train', train=np.sort(train), test=test))
    d0, donors = np.flatnonzero(sources == 'D0'), np.flatnonzero(sources != 'D0')
    a = table.Sequence.str[114:119].to_numpy(str)
    for seed in range(171001, 171031):
        train, test = train_test_split(d0, test_size=.2, random_state=seed)
        rng = np.random.default_rng(seed + 112900000)
        uniform = rng.choice(donors, size=900, replace=False)
        distance = np.full(len(donors), 12, dtype=np.int64)
        for start in range(0, len(donors), 128):
            part = codes[donors[start:start + 128]]
            distance[start:start + len(part)] = (part[:, None] != codes[train][None]).sum(axis=2).min(axis=1)
        unseen = ~np.isin(a[donors], a[train])
        matched = donors[np.lexsort((rng.random(len(donors)), distance, unseen.astype(int)))[:900]]
        for arm, additional in [('D0_only', np.array([], dtype=int)), ('uniform_900', uniform),
                                ('matched_900', matched), ('all_extra', donors)]:
            tasks.append(dict(task='old_same_budget', seed=seed, arm=arm,
                              train=np.concatenate([train, additional]), test=test))
    assert len(tasks) == 420
    for t in tasks:
        assert len(set(t['train'])) == len(t['train']) and not set(t['train']) & set(t['test'])
    write(OUT / 'shared_splits.json', [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in t.items()} for t in tasks])
    return tasks


def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), (20000, len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)),
                low=float(np.quantile(means, .025)), high=float(np.quantile(means, .975)), n=len(values))


def summarise(records):
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / 'metrics_by_source.csv', index=False)
    keys = list(metrics(np.array([1.,2.,3.]), np.array([1.,3.,2.]), ['a','b','c']))
    rng = np.random.default_rng(20261129)
    results = []
    for (task, arm, scope, rule), rows in frame.groupby(['task','arm','scope','rule'], sort=False):
        for key in keys:
            results.append(dict(task=task, arm=arm, scope=scope, rule=rule, metric=key, **bootstrap(rows[key], rng)))
    pd.DataFrame(results).to_csv(OUT / 'metric_summary.csv', index=False)
    contrasts = []
    specs = [('pooled_bridge','plus_G5','base_3383'),
             ('old_same_budget','matched_900','uniform_900'),
             ('old_same_budget','uniform_900','D0_only'),
             ('old_same_budget','matched_900','D0_only'),
             ('old_same_budget','all_extra','D0_only')]
    for task, arm, baseline in specs:
        subset = frame[(frame.task == task) & (frame.scope == 'all') & (frame.rule == 'mean')]
        left = subset[subset.arm == arm].set_index('seed')
        right = subset[subset.arm == baseline].set_index('seed')
        assert list(left.index) == list(right.index)
        for key in keys:
            diff = left[key].to_numpy() - right[key].to_numpy()
            contrasts.append(dict(task=task, comparison=arm+'-'+baseline, metric=key,
                                  **bootstrap(diff,rng), wins=int((diff>1e-12).sum()),
                                  ties=int((np.abs(diff)<=1e-12).sum()),losses=int((diff< -1e-12).sum())))
    pd.DataFrame(contrasts).to_csv(OUT / 'paired_comparisons.csv', index=False)
    write(OUT / 'summary.json', dict(status='COMPLETE', intervals='fixed-table split-bootstrap95%; no external population inference',
                                   metrics=results, contrasts=contrasts, cells=420, model_fits=421, predictions=420))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
    from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
    table, codes, extra = load_inputs()
    tasks = make_splits(table,codes)
    y, ids = table.gbsa.to_numpy(float), table.candidate_id.to_numpy(str)
    source = table.source.to_numpy(str)
    assets = json.loads((ROOT / 'configs/experiments/spearman055_20261110/assets.json').read_text())
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    backend, info = _load_backend(dict(source_path=str(identity / spec['source_path']),weight_path=str(identity / spec['weight_path'])))
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    params = estimator_parameters(backend)
    write(OUT / 'environment.json', dict(identity=info, GPU=torch.cuda.get_device_name(), workers=1))
    records, cells, started = [], [], time.perf_counter()
    for number,t in enumerate(tasks,1):
        label = f"{t['task']}_{t['seed']}_{t['arm']}"
        path = OUT / 'cells' / (label+'.npz')
        train, test = t['train'], t['test']
        assert not path.exists(), 'Existing attempts are not rerun'
        model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **params)
        tick = time.perf_counter()
        model.fit(stem2.mixed_frame(codes[train],extra[train]),y[train])
        with torch.inference_mode():
            full = model.predict(stem2.mixed_frame(codes[test],extra[test]),output_type='full')
        prediction, median = np.asarray(full['mean'],dtype=float),np.asarray(full['median'],dtype=float)
        assert prediction.shape == median.shape == (len(test),) and np.isfinite(prediction).all() and np.isfinite(median).all()
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,train=train,test=test,candidate_id=ids[test],truth=y[test],mean=prediction,median=median)
        for rule,p in [('mean',prediction),('median',median)]:
            for scope in ['all',*sorted(set(source[test]))]:
                mask = np.ones(len(test),dtype=bool) if scope == 'all' else source[test] == scope
                if mask.sum()<3:
                    continue
                records.append(dict(task=t['task'],seed=t['seed'],arm=t['arm'],scope=scope,rule=rule,
                                    train_rows=len(train),test_rows=int(mask.sum()),**metrics(y[test][mask],p[mask],ids[test][mask])))
        m = metrics(y[test],prediction,ids[test])
        cells.append(dict(task=t['task'],seed=t['seed'],arm=t['arm'],train_rows=len(train),test_rows=len(test),
                          wall_seconds=time.perf_counter()-tick,**m))
        pd.DataFrame(cells).to_csv(ROOT / args.output,index=False)
        write(OUT / 'progress.json',dict(completed=number,total=420,last=label,wall_seconds=time.perf_counter()-started))
        print(json.dumps(dict(completed=number,total=420,last=label,seconds=round(time.perf_counter()-tick,2),spearman=m['spearman'])),flush=True)
        del model, full
        gc.collect()
        torch.cuda.empty_cache()
    summarise(records)
    deployment = OUT / 'final_model'
    deployment.mkdir(exist_ok=False)
    model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5,**params)
    model.fit(stem2.mixed_frame(codes,extra),y)
    import joblib
    joblib.dump(model,deployment/'fitted_model.joblib',compress=1)
    table.to_csv(deployment/'training_context_5744.csv',index=False)
    np.savez_compressed(deployment/'features.npz',candidate_id=ids,codes=codes,extra=extra)
    write(deployment/'recipe.json',dict(model_recipe='reports/group5_release_20261124/recipe.json',
        training_rows=5744,training_target='gbsa',model_seed=20261030,identity=info,
        scoring='native mean for ranking and regression metrics; native median for shortlist',
        evaluation='held-out metrics only; final full-context model has no independent external score'))
    del model
    write(OUT/'execution_complete.json',dict(status='COMPLETE',model_fits=421,model_predictions=420,
          expected_views=3360,wall_seconds=time.perf_counter()-started,new_measurements=0))


if __name__ == '__main__':
    main()
