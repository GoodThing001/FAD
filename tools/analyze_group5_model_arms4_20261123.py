"""Paired analysis of ranking statistics from the predictive distribution (arm Q)."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
OUT = ROOT / 'reports/group5_model_arms4_20261123'
DRAWS = 20000
SEED = 2026112312
STATISTICS = ('mean', 'median', 'q10', 'q25', 'q75')


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def top10(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    return float(len(set(actual[:k]) & set(predicted[:k])) / k)


def regret(y, p):
    order = np.lexsort((np.arange(len(p)), p))
    return float(y[order[:10]].min() - y.min())


def paired(base, other):
    delta = np.asarray(other, float) - np.asarray(base, float)
    generator = np.random.default_rng(SEED)
    index = generator.integers(0, len(delta), (DRAWS, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(n=int(len(delta)), mean_base=float(np.mean(base)), mean_other=float(np.mean(other)),
                delta_mean=float(delta.mean()), delta_median=float(np.median(delta)),
                wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()), low=float(low), high=float(high))


def main():
    prior = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    y = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in prior] + [r['candidate_id'] for r in group])
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))

    records = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        saved = np.load(OUT / 'cells' / str(seed) / 'statistics.npz')
        record = dict(seed=seed)
        for name in STATISTICS:
            values = saved[name]
            assert values.shape == (len(test),)
            record[name + '_spearman'] = spearman(y[test], values)
            record[name + '_top10'] = top10(y[test], values, ids[test])
            record[name + '_regret'] = regret(y[test], values)
        records.append(record)
    with (OUT / 'metrics_recomputed.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary, contrasts = {}, {}
    for name in STATISTICS:
        summary[name] = dict(spearman_mean=float(np.mean([r[name + '_spearman'] for r in records])),
                             top10_mean=float(np.mean([r[name + '_top10'] for r in records])),
                             regret_mean=float(np.mean([r[name + '_regret'] for r in records])))
    for name in STATISTICS[1:]:
        contrasts[name] = dict(
            spearman=paired([r['mean_spearman'] for r in records], [r[name + '_spearman'] for r in records]),
            top10=paired([r['mean_top10'] for r in records], [r[name + '_top10'] for r in records]),
            regret=paired([r['mean_regret'] for r in records], [r[name + '_regret'] for r in records]))
    gate = {name: dict(spearman_gain_ge_0_003=contrasts[name]['spearman']['delta_mean'] >= 0.003,
                       interval_above_zero=contrasts[name]['spearman']['low'] > 0,
                       wins_at_least_18=contrasts[name]['spearman']['wins'] >= 18,
                       recall_not_worse_0_01=contrasts[name]['top10']['delta_mean'] >= -0.01)
            for name in contrasts}
    result = dict(date='2026-11-23', tag='group5_model_arms4_20261123',
                  design='one frozen fit per split; only the functional of the predictive distribution '
                         'used for ranking changes; identical context, splits and 508 row test sets',
                  statistics=summary, contrasts_vs_mean=contrasts, gate=gate,
                  calls=dict(model_fits=30, model_predictions=30, new_measurements=0))
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    for name in STATISTICS:
        print('%-7s Sp %.6f  top10 %.4f  regret %.4f' % (
            name, summary[name]['spearman_mean'], summary[name]['top10_mean'], summary[name]['regret_mean']))
    for name in contrasts:
        item = contrasts[name]['spearman']
        print('%-7s vs mean: dSp %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d  dTop10 %+.4f  gate %s' % (
            name, item['delta_mean'], item['low'], item['high'], item['wins'], item['ties'], item['losses'],
            contrasts[name]['top10']['delta_mean'], gate[name]))


if __name__ == '__main__':
    main()
