"""Explicit interaction models on the fixed data (server, CPU only).

  additive     48 columns: one-hot of each of the 12 design sites
  pair         1056 columns: one-hot of all 66 site pairs (16 states each)
  additive+pair
  additive+pair+mj   plus the two frozen NUPACK columns

Ridge penalty is chosen by three-fold cross-validation inside each training
context. Every model is scored against the frozen TabPFN cell on the same splits.
"""
import csv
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
from scipy.stats import rankdata, pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

TAG = 'group5_interaction_models_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
REFERENCE = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
KINDS = ('additive', 'pair', 'additive+pair', 'additive+pair+mj')
DRAWS = 20000
SEED = 2026112315


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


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


def features(codes, extra, kind):
    pieces = []
    if kind != 'pair':
        pieces.append(np.eye(4)[codes].reshape(len(codes), 48))
    if 'pair' in kind:
        columns = []
        for left, right in itertools.combinations(range(12), 2):
            index = codes[:, left] * 4 + codes[:, right]
            block = np.zeros((len(codes), 16), dtype=np.float64)
            block[np.arange(len(codes)), index] = 1.0
            columns.append(block)
        pieces.append(np.hstack(columns))
    if kind.endswith('mj'):
        pieces.append(extra)
    return np.hstack(pieces)


def fit_predict(train_x, train_y, test_x):
    folds = KFold(3, shuffle=True, random_state=20261123)
    scores = {alpha: [] for alpha in ALPHAS}
    for train_index, valid_index in folds.split(train_x):
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha).fit(train_x[train_index], train_y[train_index])
            scores[alpha].append(spearman(train_y[valid_index], model.predict(train_x[valid_index])))
    means = {alpha: float(np.mean(value)) for alpha, value in scores.items()}
    best = max(ALPHAS, key=lambda alpha: means[alpha])
    model = Ridge(alpha=best).fit(train_x, train_y)
    return model.predict(test_x), best


def paired(base, other):
    delta = np.asarray(other, float) - np.asarray(base, float)
    generator = np.random.default_rng(SEED)
    index = generator.integers(0, len(delta), (DRAWS, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(n=int(len(delta)), mean_base=float(np.mean(base)), mean_other=float(np.mean(other)),
                delta_mean=float(delta.mean()), wins=int((delta > 1e-12).sum()),
                ties=int((np.abs(delta) <= 1e-12).sum()), losses=int((delta < -1e-12).sum()),
                low=float(low), high=float(high))


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    prior = read_rows(POOLED / 'dataset.csv')
    group = read_rows(G5_INPUT)
    group.sort(key=lambda r: r['candidate_id'])
    y = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in prior] + [r['candidate_id'] for r in group])
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str), np.asarray([r['candidate_id'] for r in prior]))
    with np.load(G5, allow_pickle=False) as group_features:
        group_codes, group_extra = group_features['codes'], group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str),
                              np.asarray([r['candidate_id'] for r in group]))
    codes = np.vstack([base_codes, group_codes])
    extra = np.vstack([base_extra, group_extra])
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))
    group_index = np.arange(3383, len(y), dtype=np.int64)

    matrices = {kind: features(codes, extra, kind) for kind in KINDS}
    summary = dict(tag=TAG, date='2026-11-23', kinds=list(KINDS), alphas=list(ALPHAS),
                   context='2875 pooled + 2361 group5 = 5236',
                   selection='ridge alpha by 3-fold CV inside the training context only',
                   columns={kind: int(matrix.shape[1]) for kind, matrix in matrices.items()},
                   records=[])
    started = time.perf_counter()
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        train = np.sort(np.concatenate([np.asarray(split['train'] + split['valid'], dtype=np.int64),
                                       group_index]))
        reference = np.load(REFERENCE / 'cells' / f'{seed}_plus' / 'prediction.npy')
        record = dict(seed=seed, tabpfn_spearman=spearman(y[test], reference),
                      tabpfn_hits20=metrics(y[test], reference, ids[test])['hits20'])
        for kind in KINDS:
            matrix = matrices[kind]
            prediction, alpha = fit_predict(matrix[train], y[train], matrix[test])
            values = metrics(y[test], prediction, ids[test])
            record[kind + '_spearman'] = values['spearman']
            record[kind + '_hits20'] = values['hits20']
            record[kind + '_alpha'] = alpha
            print(json.dumps(dict(seed=seed, kind=kind, alpha=alpha, spearman=round(values['spearman'], 6))),
                  flush=True)
        summary['records'].append(record)
    with (OUT / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary['records'][0]))
        writer.writeheader()
        writer.writerows(summary['records'])
    summary['summary'] = {}
    for kind in KINDS:
        summary['summary'][kind] = dict(
            spearman_mean=float(np.mean([r[kind + '_spearman'] for r in summary['records']])),
            hits20_mean=float(np.mean([r[kind + '_hits20'] for r in summary['records']])),
            vs_tabpfn=paired([r['tabpfn_spearman'] for r in summary['records']],
                             [r[kind + '_spearman'] for r in summary['records']]))
    summary['wall_seconds'] = time.perf_counter() - started
    summary['status'] = 'COMPLETE'
    (OUT / 'analysis.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    print('TabPFN reference', round(float(np.mean([r['tabpfn_spearman'] for r in summary['records']])), 6))
    for kind in KINDS:
        item = summary['summary'][kind]['vs_tabpfn']
        print('%-18s Sp %.6f dSp %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d hits20 %.3f' % (
            kind, item['mean_other'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['ties'], item['losses'], summary['summary'][kind]['hits20_mean']))


if __name__ == '__main__':
    main()
