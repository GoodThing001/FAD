"""Transductive graph smoothing of the test predictions (zero model calls).

The 508 test sequences of a split form a small graph under the 12-site Hamming
distance. Smoothing the model's own predictions over that graph is a transductive
step that uses only test features (never labels) and can remove ranking noise that
comes from isolated queries.

  alpha   weight of the neighbour average; alpha=0 is the frozen prediction
  radius  neighbours used: distance 1 only, or distances 1-2
  weight  1/(1+distance)

Everything is done on ranks so the scale is unchanged.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
REFERENCE = ROOT / 'reports/group5_added_model_20261123'
OUT = ROOT / 'reports/group5_graph_smooth_20261123'
ALPHAS = (0.0, 0.1, 0.2, 0.3)
RADII = (1, 2)
DRAWS = 20000
SEED = 2026112323


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def top20_hits(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = set(np.lexsort((ids, y))[:k])
    return int(len(set(np.lexsort((ids, p))[:20]) & actual))


def paired(base, other):
    delta = np.asarray(other, float) - np.asarray(base, float)
    generator = np.random.default_rng(SEED)
    index = generator.integers(0, len(delta), (DRAWS, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(n=int(len(delta)), mean_base=float(np.mean(base)), mean_other=float(np.mean(other)),
                delta_mean=float(delta.mean()), wins=int((delta > 1e-12).sum()),
                ties=int((np.abs(delta) <= 1e-12).sum()), losses=int((delta < -1e-12).sum()),
                low=float(low), high=float(high))


def smooth(values, distance, alpha, radius):
    weights = np.where(distance <= radius, 1.0 / (1.0 + distance), 0.0)
    np.fill_diagonal(weights, 0.0)
    totals = weights.sum(axis=1)
    neighbour = np.where(totals > 0, (weights @ values) / np.maximum(totals, 1e-12), values)
    return (1 - alpha) * values + alpha * neighbour


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prior = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    sequences = [r['Sequence'] for r in prior] + [r['Sequence'] for r in group]
    y = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in prior] + [r['candidate_id'] for r in group])
    positions = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
    codes = np.asarray([['ACGU'.index(s[p - 1]) for p in positions] for s in sequences], dtype=np.uint8)
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))

    records = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        prediction = np.load(REFERENCE / 'cells' / f'{seed}_plus' / 'prediction.npy')
        distance = (codes[test][:, None, :] != codes[test][None, :, :]).sum(axis=2)
        record = dict(seed=seed)
        for radius in RADII:
            for alpha in ALPHAS:
                values = smooth(rankdata(prediction), distance.astype(np.float64), alpha, radius) \
                    if alpha > 0 else rankdata(prediction)
                key = f'r{radius}_a{alpha}'
                record[key + '_spearman'] = spearman(y[test], values)
                record[key + '_hits20'] = top20_hits(y[test], values, ids[test])
        records.append(record)
    with (OUT / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {}
    for radius in RADII:
        for alpha in ALPHAS:
            key = f'r{radius}_a{alpha}'
            summary[key] = dict(
                spearman_mean=float(np.mean([r[key + '_spearman'] for r in records])),
                hits20_mean=float(np.mean([r[key + '_hits20'] for r in records])),
                vs_frozen=paired([r['r1_a0.0_spearman'] for r in records],
                                 [r[key + '_spearman'] for r in records]))
    result = dict(date='2026-11-23', tag='group5_graph_smooth_20261123', alphas=list(ALPHAS),
                  radii=list(RADII), summary=summary,
                  note='transductive smoothing uses test features only; alpha=0 is the frozen prediction',
                  calls=dict(model_fits=0, new_measurements=0))
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    for radius in RADII:
        for alpha in ALPHAS:
            item = summary[f'r{radius}_a{alpha}']['vs_frozen']
            print('radius %d alpha %.1f  Sp %.6f  dSp %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d  hits20 %.3f' % (
                radius, alpha, item['mean_other'], item['delta_mean'], item['low'], item['high'],
                item['wins'], item['ties'], item['losses'], summary[f'r{radius}_a{alpha}']['hits20_mean']))


if __name__ == '__main__':
    main()
