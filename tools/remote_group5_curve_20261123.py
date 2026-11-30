"""Marginal-value curve: how much does each additional slice of group5 buy?

Same splits, same frozen TabPFN/MJ recipe and the same 508 row test sets as
``group5_added_20261123``. The context is the 2875 pooled rows plus a random
fraction (25/50/75/100 percent) of the 2361 group5 rows. Comparing the slope of
this curve with the published in-distribution learning curve tells whether the
new batch simply hits saturation or carries less value per row.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_curve_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
FRACTIONS = (0.25, 0.5, 0.75, 1.0)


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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    splits = read(POOLED / 'splits.json')
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        base_ids = base['candidate_id'].astype(str)
    with np.load(G5, allow_pickle=False) as extra_g:
        g_codes, g_extra = extra_g['codes'], extra_g['extra'].astype(np.float64)
        g_ids = extra_g['candidate_id'].astype(str)
    assert np.array_equal(base_ids, table.candidate_id.to_numpy(str))
    g_table = pd.read_csv(ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv',
                          encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    assert np.array_equal(g_ids, g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    config = dict(stem2.FIXED, stem_features=str(G5),
                  source_path=str((identity / spec['source_path']).resolve(strict=True)),
                  weight_path=str((identity / spec['weight_path']).resolve(strict=True)))

    group = np.arange(3383, len(y), dtype=np.int64)
    summary = dict(tag=TAG, date='2026-11-23', rows=int(len(y)), fractions=list(FRACTIONS),
                   model='PFN_SUBOPT_STEM2_NATIVE frozen recipe',
                   test_policy='shared 508 row test set of each saved pooled3383 split',
                   group5_rows=int(len(group)), metrics=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        inner = np.arange(len(context))
        for fraction in FRACTIONS:
            count = int(round(fraction * len(group)))
            if fraction == 1.0:
                chosen = group
            else:
                rng = np.random.default_rng([seed, 2026112305])
                chosen = np.sort(rng.choice(group, size=count, replace=False))
            rows = np.concatenate([context, chosen])
            cell = OUT / 'cells' / f'{seed}_{int(round(fraction * 100)):03d}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, fraction=fraction, group5_rows=int(len(chosen)),
                          context_rows=int(len(rows)), test_rows=int(len(test)))
            if not (cell / 'prediction.npy').exists():
                stem2.run(codes[rows], y[rows], codes[test], inner[:-1], inner[-1:], config, cell,
                          train_stem=extra[rows], test_stem=extra[test])
            prediction = np.load(cell / 'prediction.npy')
            record.update(metrics(y[test], prediction, pid[test]))
            summary['metrics'].append(record)
            print(json.dumps({k: record[k] for k in ('seed', 'fraction', 'group5_rows', 'spearman')}), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
