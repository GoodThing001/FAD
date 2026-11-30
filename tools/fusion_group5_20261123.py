"""Fusion of the two saved model families on the current fixed data.

Zero model calls: both families were already fitted on the identical context
(2875 pooled rows + 2361 group5 rows) and the identical 508 row test sets.
Equal-weight rank fusion is pre-registered here (no weight is tuned on test).

Also reports the fusion on the base context as a control, so the comparison is
not confounded with the data arm.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
PFN = ROOT / 'reports/group5_added_model_20261123'
ICL = ROOT / 'reports/group5_icl_20261123'
OUT = ROOT / 'reports/group5_model_optim_20261123'
DRAWS = 20000
SEED = 2026112309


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


def rank_scale(values):
    return rankdata(values) / len(values)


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
    OUT.mkdir(parents=True, exist_ok=True)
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
        record = dict(seed=seed, test_rows=int(len(test)))
        for arm in ('base', 'plus'):
            pfn = np.load(PFN / 'cells' / f'{seed}_{arm}' / 'prediction.npy')
            icl = np.load(ICL / 'cells' / f'{seed}_{arm}' / 'prediction.npy')
            fused = rank_scale(pfn) + rank_scale(icl)
            record.update({f'{arm}_pfn': spearman(y[test], pfn),
                           f'{arm}_icl': spearman(y[test], icl),
                           f'{arm}_fusion': spearman(y[test], fused),
                           f'{arm}_pfn_recall': top10(y[test], pfn, ids[test]),
                           f'{arm}_icl_recall': top10(y[test], icl, ids[test]),
                           f'{arm}_fusion_recall': top10(y[test], fused, ids[test])})
        records.append(record)
    with (OUT / 'fusion_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {}
    for arm in ('base', 'plus'):
        summary[arm] = dict(
            spearman={name: paired([r[f'{arm}_pfn'] for r in records], [r[f'{arm}_{name}'] for r in records])
                      for name in ('icl', 'fusion')},
            mean_spearman={name: float(np.mean([r[f'{arm}_{name}'] for r in records]))
                           for name in ('pfn', 'icl', 'fusion')},
            recall={name: paired([r[f'{arm}_pfn_recall'] for r in records],
                                 [r[f'{arm}_{name}_recall'] for r in records])
                    for name in ('icl', 'fusion')},
            mean_recall={name: float(np.mean([r[f'{arm}_{name}_recall'] for r in records]))
                         for name in ('pfn', 'icl', 'fusion')})
    gate = dict(
        fusion_beats_pfn_spearman=summary['plus']['spearman']['fusion']['low'] > 0,
        fusion_beats_icl_spearman=summary['plus']['mean_spearman']['fusion'] > summary['plus']['mean_spearman']['icl'],
        recall_not_worse_than_pfn_0_01=summary['plus']['recall']['fusion']['delta_mean'] >= -0.01)
    result = dict(date='2026-11-23', tag='group5_model_optim_20261123',
                  design='equal-weight rank fusion of the two saved model families on the identical '
                         'context (2875 pooled + 2361 group5 rows) and identical 508 row test sets; '
                         'no weight is tuned on the test rows; zero new model calls',
                  summary=summary, gate=gate,
                  call_accounting=dict(model_fits=0, model_predictions=0, new_measurements=0))
    (OUT / 'fusion_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                              encoding='utf-8')
    for arm in ('base', 'plus'):
        block = summary[arm]
        print(arm, 'mean Sp pfn %.6f icl %.6f fusion %.6f' % (
            block['mean_spearman']['pfn'], block['mean_spearman']['icl'], block['mean_spearman']['fusion']))
        for name in ('icl', 'fusion'):
            item = block['spearman'][name]
            print('   fusion-vs-pfn (%s): delta %+.6f [%+.6f,%+.6f] W/T/L %d/%d/%d' % (
                name, item['delta_mean'], item['low'], item['high'], item['wins'], item['ties'], item['losses']))
        print('   mean recall pfn %.4f icl %.4f fusion %.4f' % (
            block['mean_recall']['pfn'], block['mean_recall']['icl'], block['mean_recall']['fusion']))
    print(json.dumps(gate, ensure_ascii=False))


if __name__ == '__main__':
    main()
