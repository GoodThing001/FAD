"""Blend the frozen model ranking with a local-neighbour ranking (free, no fits).

The model is fitted once; here its test predictions are combined with a
neighbour-weighted average of the context labels (kNN over the 12 design sites).
Blending is done on ranks, so the two scores are on the same scale.

Weights: 1.0 at distance 1, 0.5 at distance 2, 0.25 at distance 3, nothing beyond.
Alpha is reported over a fixed grid (0.0 = pure model), so no test-driven tuning is
hidden: any alpha that is reported as positive is one of a pre-declared grid.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
REFERENCE = ROOT / 'reports/group5_added_model_20261123'
OUT = ROOT / 'reports/group5_blend_20261123'
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.5)
WEIGHTS = {1: 1.0, 2: 0.5, 3: 0.25}
DRAWS = 20000
SEED = 2026112316


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def top20_hits(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = set(np.lexsort((ids, y))[:k])
    return int(len(set(np.lexsort((ids, p))[:20]) & actual))


def local_estimate(codes, context_rows, context_y, test_rows):
    """Neighbour-weighted mean of context labels for every test row (exact distances)."""
    lookup = np.full(4, 0.0)
    for depth, weight in WEIGHTS.items():
        lookup[depth] = weight
    reference = codes[context_rows]
    query = codes[test_rows]
    total = np.zeros(len(query), dtype=np.float64)
    weight_sum = np.zeros(len(query), dtype=np.float64)
    block = 64
    for start in range(0, len(query), block):
        piece = query[start:start + block]
        distance = (piece[:, None, :] != reference[None, :, :]).sum(axis=2)
        weights = np.where(distance < len(lookup), lookup[np.minimum(distance, len(lookup) - 1)], 0.0)
        total[start:start + block] = (weights * context_y[None, :]).sum(axis=1)
        weight_sum[start:start + block] = weights.sum(axis=1)
    default = float(np.mean(context_y))
    return np.where(weight_sum > 0, total / np.maximum(weight_sum, 1e-12), default)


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
    sequences = [r['Sequence'] for r in prior] + [r['Sequence'] for r in group]
    y = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in prior] + [r['candidate_id'] for r in group])
    positions = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
    codes = np.asarray([['ACGU'.index(s[p - 1]) for p in positions] for s in sequences], dtype=np.uint8)
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))
    group_index = np.arange(3383, len(y), dtype=np.int64)

    records = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.concatenate([np.asarray(split['train'] + split['valid'], dtype=np.int64),
                                          group_index]))
        prediction = np.load(REFERENCE / 'cells' / f'{seed}_plus' / 'prediction.npy')
        local = local_estimate(codes, context, y[context], test)
        record = dict(seed=seed)
        for alpha in ALPHAS:
            blended = (1 - alpha) * rankdata(prediction) + alpha * rankdata(local)
            record[f'spearman_{alpha}'] = spearman(y[test], blended)
            record[f'hits20_{alpha}'] = top20_hits(y[test], blended, ids[test])
        records.append(record)
    with (OUT / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {}
    for alpha in ALPHAS:
        summary[str(alpha)] = dict(
            spearman_mean=float(np.mean([r[f'spearman_{alpha}'] for r in records])),
            hits20_mean=float(np.mean([r[f'hits20_{alpha}'] for r in records])),
            vs_pure_model=paired([r['spearman_0.0'] for r in records],
                                 [r[f'spearman_{alpha}'] for r in records]))
    result = dict(date='2026-11-23', tag='group5_blend_20261123', alphas=list(ALPHAS),
                  local_weights={str(k): v for k, v in WEIGHTS.items()},
                  summary=summary,
                  note='alpha=0.0 is the frozen model; any positive alpha is part of a pre-declared grid',
                  calls=dict(model_fits=0, new_measurements=0))
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    for alpha in ALPHAS:
        item = summary[str(alpha)]['vs_pure_model']
        print('alpha %.1f  Sp %.6f  dSp %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d  hits20 %.3f' % (
            alpha, item['mean_other'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['ties'], item['losses'], summary[str(alpha)]['hits20_mean']))


if __name__ == '__main__':
    main()
