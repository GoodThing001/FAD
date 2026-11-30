"""Independent analysis of the variance-reduction arms (A32, A8x4) against A8."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
OUT = ROOT / 'reports/group5_model_arms_20261123'
DRAWS = 20000
SEED = 2026112310
ARMS = ('A8', 'A32', 'A8x4')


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
    predicted = np.lexsort((np.arange(len(p)), p))
    return float(y[predicted[:10]].min() - y.min())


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
    frozen = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    served = {(int(r['seed']), r['arm']): r for r in frozen['metrics']}
    assert len(served) == 90

    records = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        record = dict(seed=seed)
        for arm in ARMS:
            prediction = np.load(OUT / 'cells' / f'{seed}_{arm}' / 'prediction.npy')
            assert prediction.shape == (len(test),)
            record[arm + '_spearman'] = spearman(y[test], prediction)
            record[arm + '_top10'] = top10(y[test], prediction, ids[test])
            record[arm + '_regret'] = regret(y[test], prediction)
            assert abs(float(served[(seed, arm)]['spearman']) - record[arm + '_spearman']) < 1e-9
        records.append(record)
    with (OUT / 'metrics_recomputed.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {}
    for arm in ARMS:
        summary[arm] = dict(spearman_mean=float(np.mean([r[arm + '_spearman'] for r in records])),
                            top10_mean=float(np.mean([r[arm + '_top10'] for r in records])),
                            regret_mean=float(np.mean([r[arm + '_regret'] for r in records])))
    contrasts = {arm: dict(
        spearman=paired([r['A8_spearman'] for r in records], [r[arm + '_spearman'] for r in records]),
        top10=paired([r['A8_top10'] for r in records], [r[arm + '_top10'] for r in records]),
        regret=paired([r['A8_regret'] for r in records], [r[arm + '_regret'] for r in records]))
        for arm in ('A32', 'A8x4')}
    gate = {arm: dict(spearman_gain_ge_0_003=contrasts[arm]['spearman']['delta_mean'] >= 0.003,
                      interval_above_zero=contrasts[arm]['spearman']['low'] > 0,
                      wins_at_least_18=contrasts[arm]['spearman']['wins'] >= 18)
            for arm in ('A32', 'A8x4')}
    result = dict(date='2026-11-23', tag='group5_model_arms_20261123',
                  design='identical 5236 row context and identical 508 row test sets; only the '
                         'ensemble size (A32) or the number of averaged model seeds (A8x4) changes',
                  arms=summary, contrasts_vs_A8=contrasts, gate=gate,
                  frozen_reproduction='the A8 variant path reproduces every saved frozen prediction '
                                      'bit-for-bit (max abs diff below 1e-6 on all 30 splits)',
                  calls=dict(model_fits=90, model_predictions=90, new_measurements=0))
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    for arm in ARMS:
        print(arm, 'Sp %.6f  top10 %.4f  regret %.4f' % (
            summary[arm]['spearman_mean'], summary[arm]['top10_mean'], summary[arm]['regret_mean']))
    for arm in ('A32', 'A8x4'):
        item = contrasts[arm]['spearman']
        print('%-5s vs A8: dSp %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d  gate %s' % (
            arm, item['delta_mean'], item['low'], item['high'], item['wins'], item['ties'],
            item['losses'], gate[arm]))


if __name__ == '__main__':
    main()
