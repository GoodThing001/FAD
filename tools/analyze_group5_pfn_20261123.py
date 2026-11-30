"""Independent local analysis of the group5 paired PFN(MJ) comparison.

Reads the pulled predictions, recomputes every metric from the frozen splits and
labels, and reports paired deltas over the 30 saved splits. No model call.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
TAG = 'group5_added_model_20261123'
OUT = ROOT / 'reports' / TAG
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
SPLITS = POOLED / 'splits.json'
DATASET = POOLED / 'dataset.csv'
DRAWS = 20000
SEED = 2026112304
METRICS = ('spearman', 'top10_recall', 'hits20', 'precision20', 'best10_regret', 'batch_mean')


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    top20 = predicted[:20]
    hit = len(set(actual[:k]) & set(top20))
    return dict(spearman=spearman(y, p),
                top10_recall=float(len(set(actual[:k]) & set(predicted[:k])) / k),
                hits20=int(hit), precision20=float(hit / 20),
                best10_regret=float(y[predicted[:10]].min() - y.min()),
                batch_mean=float(y[top20].mean()))


def paired(base, other):
    delta = np.asarray(other, float) - np.asarray(base, float)
    generator = np.random.default_rng(SEED)
    index = generator.integers(0, len(delta), (DRAWS, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(n=int(len(delta)), mean_base=float(np.mean(base)), mean_other=float(np.mean(other)),
                delta_mean=float(delta.mean()), delta_median=float(np.median(delta)),
                wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()), low=float(low), high=float(high),
                interval='split_randomness_CI')


def main():
    table = read_rows(DATASET)
    group = read_rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    labels = np.asarray([float(r['gbsa']) for r in table] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in table] + [r['candidate_id'] for r in group])
    splits = json.loads(SPLITS.read_text(encoding='utf-8-sig'))
    assert len(table) == 3383 and len(group) == 2361 and len(labels) == 5744

    frozen = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    server = {(int(r['seed']), r['arm']): r for r in frozen['metrics']}
    assert len(server) == 60

    rows = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        record = dict(seed=seed, test_rows=len(test))
        for arm in ('base', 'plus'):
            prediction = np.load(OUT / 'cells' / f'{seed}_{arm}' / 'prediction.npy')
            assert prediction.shape == (len(test),)
            values = metrics(labels[test], prediction, ids[test])
            record.update({arm + '_' + key: value for key, value in values.items()})
            served = server[(seed, arm)]
            for key in METRICS:
                if key in served:
                    assert abs(float(served[key]) - values[key]) < 1e-9, (seed, arm, key)
        rows.append(record)
    with (OUT / 'metrics_recomputed.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {key: paired([r['base_' + key] for r in rows], [r['plus_' + key] for r in rows])
               for key in METRICS}
    verdict = dict(
        spearman_gain_ge_0_005=summary['spearman']['delta_mean'] >= 0.005,
        spearman_interval_above_zero=summary['spearman']['low'] > 0,
        spearman_wins_at_least_18=summary['spearman']['wins'] >= 18,
        recall_loss_within_0_01=summary['top10_recall']['delta_mean'] >= -0.01,
        recall_interval_lower_ge_minus_0_01=summary['top10_recall']['low'] >= -0.01)
    result = dict(tag=TAG, date='2026-11-23', status='COMPLETE_INDEPENDENT_RECOMPUTE',
                  design=dict(base='pooled 3383 train+valid rows (2875) as context',
                              plus='same rows + all 2361 group5 rows (5236) as context',
                              test='the shared 508 row test set of each saved pooled3383 split',
                              splits=len(rows), model=frozen['model'],
                              features=frozen['feature_ids'], model_seed=20261030,
                              group5_role='context only; never evaluated, never used for selection'),
                  server=dict(summary_status=frozen.get('status'), n_cells=len(server),
                              wall_seconds=frozen.get('wall_seconds')),
                  metrics=summary,
                  verdict=verdict,
                  scope='Paired comparison on 30 source-stratified historical splits. The 2361 '
                        'group5 rows are all in the context; no group5 row is ever a query. '
                        'Intervals describe split stability, not a new blind test.',
                  calls=dict(model_fits=60, model_predictions=60, real_measurements=0))
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    for key in METRICS:
        item = summary[key]
        print('%-14s base %.6f plus %.6f delta %+.6f [%+.6f,%+.6f] %d/%d/%d' % (
            key, item['mean_base'], item['mean_other'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['ties'], item['losses']))
    print(json.dumps(verdict, ensure_ascii=False))


if __name__ == '__main__':
    main()
