"""Unified paired analysis of every model-side arm tried on the fixed data.

Reference cell: the frozen P_B/MJ recipe with 8 views on the 5236 row context (A8).
All arms share the identical context, splits and 508 row test sets, so the only
difference is the modelling choice under test.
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
ARMS = {
    'A32_more_views': ROOT / 'reports/group5_model_arms_20261123',
    'A8x4_multi_seed': ROOT / 'reports/group5_model_arms_20261123',
    'R3_additive_prior': ROOT / 'reports/group5_model_arms2_20261123',
    'R2_near_context': ROOT / 'reports/group5_model_arms2_20261123',
    'L1_label_smoothing': ROOT / 'reports/group5_model_arms3_20261123',
    'L2_label_smoothing': ROOT / 'reports/group5_model_arms3_20261123',
}
CELL_TAGS = {
    'A32_more_views': 'A32', 'A8x4_multi_seed': 'A8x4',
    'R3_additive_prior': 'R3_additive_prior', 'R2_near_context': 'R2_near_context',
    'L1_label_smoothing': 'L1', 'L2_label_smoothing': 'L2',
}
OUT = ROOT / 'reports/group5_model_optim_20261123'
DRAWS = 20000
SEED = 2026112311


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
    missing = {}
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        record = dict(seed=seed)
        reference = np.load(REFERENCE / 'cells' / f'{seed}_plus' / 'prediction.npy')
        record['A8_spearman'] = spearman(y[test], reference)
        record['A8_top10'] = top10(y[test], reference, ids[test])
        record['A8_regret'] = regret(y[test], reference)
        for arm, folder in ARMS.items():
            path = folder / 'cells' / f'{seed}_{CELL_TAGS[arm]}' / 'prediction.npy'
            if not path.exists():
                missing.setdefault(arm, []).append(seed)
                continue
            prediction = np.load(path)
            record[arm + '_spearman'] = spearman(y[test], prediction)
            record[arm + '_top10'] = top10(y[test], prediction, ids[test])
            record[arm + '_regret'] = regret(y[test], prediction)
        records.append(record)
    fields = ['seed', 'A8_spearman', 'A8_top10', 'A8_regret']
    for arm in ARMS:
        for metric in ('spearman', 'top10', 'regret'):
            key = arm + '_' + metric
            if all(key in record for record in records):
                fields.append(key)
    with (OUT / 'arms_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)

    summary = {}
    for arm in ARMS:
        key = arm + '_spearman'
        if not all(key in record for record in records):
            summary[arm] = dict(status='INCOMPLETE', missing_splits=missing.get(arm, []))
            continue
        summary[arm] = dict(
            status='COMPLETE',
            spearman_mean=float(np.mean([record[key] for record in records])),
            top10_mean=float(np.mean([record[arm + '_top10'] for record in records])),
            regret_mean=float(np.mean([record[arm + '_regret'] for record in records])),
            spearman=paired([record['A8_spearman'] for record in records],
                            [record[key] for record in records]),
            top10=paired([record['A8_top10'] for record in records],
                         [record[arm + '_top10'] for record in records]),
            regret=paired([record['A8_regret'] for record in records],
                          [record[arm + '_regret'] for record in records]))
    gate = {arm: (dict(spearman_gain_ge_0_003=item['spearman']['delta_mean'] >= 0.003,
                       interval_above_zero=item['spearman']['low'] > 0,
                       wins_at_least_18=item['spearman']['wins'] >= 18)
                  if item['status'] == 'COMPLETE' else dict(status='INCOMPLETE'))
            for arm, item in summary.items()}
    result = dict(date='2026-11-23', tag='group5_model_optim_20261123',
                  reference='A8: frozen P_B/MJ, 8 views, seed 20261030, 5236 row context',
                  reference_spearman=float(np.mean([record['A8_spearman'] for record in records])),
                  arms=summary, gate=gate,
                  scope='All arms share the identical context, the identical 30 splits and the '
                        'identical 508 row test sets. Intervals describe split stability.',
                  calls=dict(model_fits=90 + 60 + 60, model_predictions=90 + 60 + 60,
                             fusion_fits=0, new_measurements=0))
    (OUT / 'arms_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                            encoding='utf-8')
    print('reference A8 Spearman %.6f' % result['reference_spearman'])
    for arm, item in summary.items():
        if item['status'] != 'COMPLETE':
            print('%-20s INCOMPLETE %s' % (arm, item.get('missing_splits')))
            continue
        block = item['spearman']
        print('%-20s Sp %.6f  dSp %+.6f [%+.6f,%+.6f] W/T/L %2d/%2d/%2d  regret %.4f  gate %s' % (
            arm, item['spearman_mean'], block['delta_mean'], block['low'], block['high'],
            block['wins'], block['ties'], block['losses'], item['regret_mean'], gate[arm]))


if __name__ == '__main__':
    main()
