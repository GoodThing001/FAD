"""Stacking with inner cross-validated weights (no test-driven tuning).

Base models, all fitted inside the training context only:
  tabpfn_mean    the frozen P_B/MJ recipe, mean of the predictive distribution
  tabpfn_median  the same fit, median of the predictive distribution
  pair_ridge     ridge on 48 site one-hot + 1056 site-pair one-hot
  knn_local      neighbour-weighted mean of context labels (distance 1/2/3)

Inner loop: three folds inside the context. Each base model is fitted on two folds
and scored on the third, so the weights are chosen from inner Spearman only. The
final fit uses the full context, and the weights are applied to the test
predictions on ranks.
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_stack_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
MODELS = ('tabpfn_mean', 'tabpfn_median', 'pair_ridge', 'knn_local')
ALPHAS = (10.0, 100.0, 1000.0)
GRID_STEP = 0.2


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    return dict(spearman=spearman(y, p),
                top10_recall=float(len(set(actual[:k]) & set(predicted[:k])) / k),
                hits20=int(len(set(actual[:k]) & set(predicted[:20]))),
                best10_regret=float(y[predicted[:10]].min() - y.min()))


def pair_features(codes):
    blocks = [np.eye(4)[codes].reshape(len(codes), 48)]
    for left, right in itertools.combinations(range(12), 2):
        index = codes[:, left] * 4 + codes[:, right]
        block = np.zeros((len(codes), 16), dtype=np.float64)
        block[np.arange(len(codes)), index] = 1.0
        blocks.append(block)
    return np.hstack(blocks)


def knn_local(codes, train_rows, train_y, query_rows):
    lookup = np.zeros(4)
    lookup[1], lookup[2], lookup[3] = 1.0, 0.5, 0.25
    reference = codes[train_rows]
    query = codes[query_rows]
    total = np.zeros(len(query))
    weight_sum = np.zeros(len(query))
    for start in range(0, len(query), 64):
        piece = query[start:start + 64]
        distance = (piece[:, None, :] != reference[None, :, :]).sum(axis=2)
        weights = np.where(distance < 4, lookup[np.minimum(distance, 3)], 0.0)
        total[start:start + 64] = (weights * train_y[None, :]).sum(axis=1)
        weight_sum[start:start + 64] = weights.sum(axis=1)
    return np.where(weight_sum > 0, total / np.maximum(weight_sum, 1e-12), float(train_y.mean()))


def weights_grid():
    steps = int(round(1.0 / GRID_STEP))
    grid = []
    for a in range(steps + 1):
        for b in range(steps + 1 - a):
            for c in range(steps + 1 - a - b):
                d = steps - a - b - c
                grid.append((a * GRID_STEP, b * GRID_STEP, c * GRID_STEP, d * GRID_STEP))
    return [vector for vector in grid if all(w <= 0.8 for w in vector)]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    g_table = pd.read_csv(G5_INPUT, encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str), table.candidate_id.to_numpy(str))
    with np.load(G5, allow_pickle=False) as group_features:
        g_codes, g_extra = group_features['codes'], group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str), g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    splits = read(POOLED / 'splits.json')[:limit]
    group = np.arange(3383, len(y), dtype=np.int64)
    pairs = pair_features(codes)

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    backend, identity_info = _load_backend(dict(
        source_path=str((identity / spec['source_path']).resolve(strict=True)),
        weight_path=str((identity / spec['weight_path']).resolve(strict=True))))
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parameters = estimator_parameters(backend)

    def tabpfn(rows, target, query_rows):
        x = stem2.mixed_frame(codes[rows], extra[rows])
        query = stem2.mixed_frame(codes[query_rows], extra[query_rows])
        model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
        model.fit(x, target)
        with torch.inference_mode():
            full = model.predict(query, output_type='full', quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        mean = np.asarray(full['mean'], dtype=np.float64)
        median = np.asarray(full['median'], dtype=np.float64)
        del model
        torch.cuda.empty_cache()
        return mean, median

    def ridge(rows, target, query_rows, alpha):
        model = Ridge(alpha=alpha).fit(pairs[rows], target)
        return model.predict(pairs[query_rows])

    grid = weights_grid()
    summary = dict(tag=TAG, date='2026-11-23', models=list(MODELS), grid_step=GRID_STEP,
                   ridge_alphas=list(ALPHAS), identity=identity_info, records=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        reference = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
        record = dict(seed=seed, frozen_spearman=spearman(y[test], reference),
                      frozen_hits20=metrics(y[test], reference, pid[test])['hits20'])
        inner = {name: np.zeros(len(rows)) for name in MODELS}
        folds = KFold(3, shuffle=True, random_state=seed)
        for train_index, valid_index in folds.split(rows):
            train_rows, valid_rows = rows[train_index], rows[valid_index]
            mean, median = tabpfn(train_rows, y[train_rows], valid_rows)
            inner['tabpfn_mean'][valid_index] = mean
            inner['tabpfn_median'][valid_index] = median
            inner['pair_ridge'][valid_index] = ridge(train_rows, y[train_rows], valid_rows, 1000.0)
            inner['knn_local'][valid_index] = knn_local(codes, train_rows, y[train_rows], valid_rows)
        inner_scores = {name: spearman(y[rows], value) for name, value in inner.items()}
        inner_ranks = np.column_stack([rankdata(inner[name]) for name in MODELS])
        best, best_score = None, -2.0
        for vector in grid:
            score = spearman(y[rows], inner_ranks @ np.asarray(vector))
            if score > best_score:
                best, best_score = vector, score
        test_mean, test_median = tabpfn(rows, y[rows], test)
        test_scores = {'tabpfn_mean': test_mean, 'tabpfn_median': test_median,
                       'pair_ridge': ridge(rows, y[rows], test, 1000.0),
                       'knn_local': knn_local(codes, rows, y[rows], test)}
        test_ranks = np.column_stack([rankdata(test_scores[name]) for name in MODELS])
        stacked = test_ranks @ np.asarray(best)
        record.update(weights={name: float(value) for name, value in zip(MODELS, best)},
                      inner_scores={name: float(value) for name, value in inner_scores.items()},
                      inner_stacked=float(best_score),
                      stacked_spearman=spearman(y[test], stacked),
                      stacked_hits20=metrics(y[test], stacked, pid[test])['hits20'],
                      mean_spearman=spearman(y[test], test_mean),
                      median_spearman=spearman(y[test], test_median))
        summary['records'].append(record)
        cell = OUT / 'cells' / str(seed)
        cell.mkdir(parents=True, exist_ok=True)
        np.savez(cell / 'predictions.npz', stacked=stacked, test=test,
                 **{name: value for name, value in test_scores.items()})
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                          for k, v in record.items() if k != 'weights'}), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    summary['status'] = 'COMPLETE'
    summary['wall_seconds'] = time.perf_counter() - started
    write(OUT / 'summary.json', summary)
    print(json.dumps(dict(status='COMPLETE', splits=len(summary['records']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
