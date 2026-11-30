"""Marginal value of the group5 rows: local slope versus the pooled learning curve.

Recomputes every curve cell from the pulled predictions and compares the observed
per-row value of the group5 rows with the in-distribution slope of the published
pooled3383 learning curve.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/group5_curve_20261123'
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
CURVE = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_topk_curve_20261113/metrics.csv')


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def main():
    prior = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    labels = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))

    base = {}
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        prediction = np.load(ROOT / 'reports/group5_added_model_20261123/cells' / f'{seed}_base' / 'prediction.npy')
        base[seed] = spearman(labels[test], prediction)

    curve = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        record = dict(seed=seed, n_group5=0, n_context=2875, spearman=base[seed])
        for percent in (25, 50, 75, 100):
            prediction = np.load(OUT / 'cells' / f'{seed}_{percent:03d}' / 'prediction.npy')
            record[f'n_group5_{percent}'] = round(100 * percent)  # placeholder overwritten below
            record['spearman_' + str(percent)] = spearman(labels[test], prediction)
        record.update(n_group5_25=590, n_group5_50=1180, n_group5_75=1771, n_group5_100=2361)
        curve.append(record)
    for record in curve:
        for percent in (25, 50, 75, 100):
            record['delta_' + str(percent)] = record['spearman_' + str(percent)] - record['spearman']

    def aggregate(prefix):
        values = np.asarray([r[prefix] for r in curve])
        return dict(mean=float(values.mean()), std=float(values.std(ddof=1)))

    generator = np.random.default_rng(2026112307)
    index = generator.integers(0, len(curve), (20000, len(curve)))
    summary = {}
    for percent in (25, 50, 75, 100):
        delta = np.asarray([r['delta_' + str(percent)] for r in curve])
        low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
        summary[str(percent)] = dict(group5_rows={25: 590, 50: 1180, 75: 1771, 100: 2361}[percent],
                                     spearman_mean=aggregate('spearman_' + str(percent))['mean'],
                                     delta_mean=float(delta.mean()),
                                     low=float(low), high=float(high),
                                     wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()))

    published = {}
    for row in rows(CURVE):
        if row['model'] != 'PFN':
            continue
        published.setdefault(int(row['n']), []).append(float(row['spearman']))
    sizes = sorted(published)
    means = {size: float(np.mean(published[size])) for size in sizes}
    slope = (means[2875] - means[2500]) / (2875 - 2500)

    observed = summary['100']['delta_mean']
    linear_expected = slope * 2361
    log_b = (means[2875] - means[500]) / np.log(2875 / 500)
    log_expected = log_b * np.log((2875 + 2361) / 2875)
    result = dict(date='2026-11-23', status='COMPLETE_INDEPENDENT_RECOMPUTE',
                  curve=summary,
                  published_curve={str(size): round(means[size], 6) for size in sizes},
                  in_distribution_slope_per_row=slope,
                  expected_if_same_marginal_value=dict(linear_continuation=linear_expected,
                                                       log_linear_fit=log_expected),
                  observed=observed,
                  observed_share_of_linear_expectation=float(observed / linear_expected),
                  per_row_value=dict(group5=observed / 2361, pooled_top=slope),
                  scope='The published curve is nested random subsets of the same 3383 pool; this curve '
                        'adds random slices of the separate group5 batch to the same base context.')
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    print(json.dumps({k: summary[k] for k in summary}, ensure_ascii=False, indent=1))
    print(json.dumps({k: result[k] for k in ('published_curve', 'in_distribution_slope_per_row',
                                             'expected_if_same_marginal_value', 'observed',
                                             'observed_share_of_linear_expectation', 'per_row_value')},
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
