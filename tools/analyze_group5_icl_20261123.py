"""Cross-model paired analysis for the TabICLv2 arms and comparison with the PFN arms.

Recomputes every metric locally from the pulled predictions and reports the same
paired statistics for both models, so the data gain can be read independently of
the model family.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
ICL = ROOT / 'reports/group5_icl_20261123'
PFN = ROOT / 'reports/group5_added_model_20261123'
DRAWS = 20000
SEED = 2026112308
METRICS = ('spearman', 'top10_recall', 'hits20', 'precision20')


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    hit = len(set(actual[:k]) & set(predicted[:20]))
    return dict(spearman=spearman(y, p),
                top10_recall=float(len(set(actual[:k]) & set(predicted[:k])) / k),
                hits20=int(hit), precision20=float(hit / 20))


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
    prior = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    labels = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    ids = np.asarray([r['candidate_id'] for r in prior] + [r['candidate_id'] for r in group])
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))

    model_rows = {'PFN': [], 'ICL': []}
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        for model, folder in (('PFN', PFN), ('ICL', ICL)):
            record = dict(seed=seed)
            for arm in ('base', 'plus'):
                prediction = np.load(folder / 'cells' / f'{seed}_{arm}' / 'prediction.npy')
                values = metrics(labels[test], prediction, ids[test])
                record.update({arm + '_' + k: v for k, v in values.items()})
            record['delta_spearman'] = record['plus_spearman'] - record['base_spearman']
            model_rows[model].append(record)

    summary = {model: {key: paired([r['base_' + key] for r in data], [r['plus_' + key] for r in data])
                       for key in METRICS} for model, data in model_rows.items()}
    per_split_delta = {model: np.asarray([r['delta_spearman'] for r in data])
                       for model, data in model_rows.items()}
    difference = paired([r['plus_spearman'] - r['base_spearman'] for r in model_rows['PFN']],
                        [r['plus_spearman'] - r['base_spearman'] for r in model_rows['ICL']])
    result = dict(date='2026-11-23', status='COMPLETE_INDEPENDENT_RECOMPUTE',
                  design='identical splits, contexts and test sets as group5_added_20261123; '
                         'only the model family changes (TabICLv2 P12+MJ)',
                  models=summary,
                  delta_spearman_by_model={model: dict(mean=float(v.mean()), std=float(v.std(ddof=1)),
                                                       min=float(v.min()), max=float(v.max()))
                                           for model, v in per_split_delta.items()},
                  correlated_gain=float(np.corrcoef(per_split_delta['PFN'], per_split_delta['ICL'])[0, 1]),
                  icl_minus_pfn_delta=dict(mean=float(np.mean(per_split_delta['ICL'] - per_split_delta['PFN'])),
                                           note='positive means the TabICL family gains more from the same batch'),
                  icl_minus_pfn_paired=difference,
                  scope='Cross-model check on saved splits. Intervals describe split stability; '
                        'no new blind test and no new labels.',
                  calls=dict(icl_fits=60, icl_predictions=60, new_measurements=0))
    (ICL / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    for model in ('PFN', 'ICL'):
        item = summary[model]['spearman']
        print('%-4s spearman base %.6f plus %.6f delta %+.6f [%+.6f,%+.6f] %d/%d/%d' % (
            model, item['mean_base'], item['mean_other'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['ties'], item['losses']))
        item = summary[model]['top10_recall']
        print('     top10    base %.6f plus %.6f delta %+.6f [%+.6f,%+.6f] %d/%d/%d' % (
            item['mean_base'], item['mean_other'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['ties'], item['losses']))
    print(json.dumps(dict(correlated_gain=result['correlated_gain'],
                          icl_minus_pfn=result['icl_minus_pfn_delta']['mean']), ensure_ascii=False))


if __name__ == '__main__':
    main()
