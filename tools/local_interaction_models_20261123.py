"""Explicit interaction models on the fixed data (local, CPU only).

The frozen TabPFN is a general in-context learner. This script tests the opposite
prior: write the interaction structure down explicitly and fit a regularised
linear model on it.

  additive     48 columns: one-hot of each of the 12 design sites
  pair         1056 columns: one-hot of all 66 site pairs (16 states each)
  additive+pair
  additive+pair+MJ   plus the two frozen NUPACK columns

Ridge penalty is chosen by three-fold cross-validation inside each training
context, so no test row participates in selection. Every model is scored on the
same 30 splits and the same 508 row test sets as the TabPFN reference.
"""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
REFERENCE = ROOT / 'reports/group5_added_model_20261123'
OUT = ROOT / 'reports/group5_interaction_models_20261123'
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
DRAWS = 20000
SEED = 2026112315


def rows(path):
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
    if kind.startswith('additive') or kind.endswith('+pair') or kind in ('pair',):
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
    if kind.endswith('+mj'):
        pieces.append(extra)
    return np.hstack(pieces)


def fit_predict(train_x, train_y, test_x):
    folds = KFold(3, shuffle=True, random_state=20261123)
    scores = {alpha: [] for alpha in ALPHAS}
    for train_index, valid_index in folds.split(train_x):
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha).fit(train_x[train_index], train_y[train_index])
            prediction = model.predict(train_x[valid_index])
            scores[alpha].append(spearman(train_y[valid_index], prediction))
    means = {alpha: float(np.mean(value)) for alpha, value in scores.items()}
    best = max(ALPHAS, key=lambda alpha: means[alpha] + 1e-9 * (1.0 / alpha))
    model = Ridge(alpha=best).fit(train_x, train_y)
    return model.predict(test_x), best, means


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
    OUT.mkdir(parents=True, exist_ok=True)
    prior = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    y = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in prior] + [r['candidate_id'] for r in group])
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str),
                              np.asarray([r['candidate_id'] for r in prior]))
    with np.load(ROOT / 'reports/group5_mj_local.npz', allow_pickle=False) as group_features:
        group_codes, group_extra = group_features['codes'], group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str),
                              np.asarray([r['candidate_id'] for r in group]))
    codes = np.vstack([base_codes, group_codes])
    extra = np.vstack([base_extra, group_extra])
    assert codes.shape == (5744, 12) and extra.shape == (5744, 2)
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))
    group_index = np.arange(3383, len(y), dtype=np.int64)

    kinds = ('additive', 'pair', 'additive+pair', 'additive+pair+mj')
    summary = dict(date='2026-11-23', kinds=list(kinds), alphas=list(ALPHAS),
                   context='2875 pooled train+valid rows + 2361 group5 rows = 5236',
                   selection='ridge alpha by 3-fold CV inside the training context only',
                   metrics=[], records=[])
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        train = np.sort(np.concatenate([np.asarray(split['train'] + split['valid'], dtype=np.int64),
                                       group_index]))
        reference = np.load(REFERENCE / 'cells' / f'{seed}_plus' / 'prediction.npy')
        record = dict(seed=seed, tabpfn_spearman=spearman(y[test], reference),
                      tabpfn_hits20=metrics(y[test], reference, ids[test])['hits20'])
        for kind in kinds:
            matrix = features(codes, extra, kind)
            prediction, alpha, means = fit_predict(matrix[train], y[train], matrix[test])
            values = metrics(y[test], prediction, ids[test])
            summary['metrics'].append(dict(seed=seed, kind=kind, alpha=alpha, columns=int(matrix.shape[1]),
                                           **values))
            record[kind + '_spearman'] = values['spearman']
            record[kind + '_hits20'] = values['hits20']
            print(json.dumps(dict(seed=seed, kind=kind, alpha=alpha, spearman=round(values['spearman'], 6))),
                  flush=True)
        summary['records'].append(record)
    with (OUT / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary['records'][0]))
        writer.writeheader()
        writer.writerows(summary['records'])
    summary['summary'] = {}
    for kind in kinds:
        summary['summary'][kind] = dict(
            spearman_mean=float(np.mean([r[kind + '_spearman'] for r in summary['records']])),
            hits20_mean=float(np.mean([r[kind + '_hits20'] for r in summary['records']])),
            vs_tabpfn=paired([r['tabpfn_spearman'] for r in summary['records']],
                             [r[kind + '_spearman'] for r in summary['records']]))
    (OUT / 'analysis.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    print('TabPFN reference', round(float(np.mean([r['tabpfn_spearman'] for r in summary['records']])), 6))
    for kind in kinds:
        item = summary['summary'][kind]['vs_tabpfn']
        print('%-18s Sp %.6f dSp %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d' % (
            kind, item['mean_other'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['ties'], item['losses']))


if __name__ == '__main__':
    main()
