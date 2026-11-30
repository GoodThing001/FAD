"""Paired PFN(MJ) comparison: pooled 3383 training versus 3383 + group5 2361.

Runs on the server in the frozen TabPFN-3.5 environment. For every saved
source-stratified split of ``pooled3383_20261113`` the shared 508 row test set is
scored twice with the identical frozen P_B/MJ recipe:

  base : context = train + valid rows of the 3383 pool            (2875 rows)
  plus : context = the same rows + all 2361 group5 rows           (5236 rows)

The test rows are never used for fitting, selection or tuning, and the group5 rows
are added to the context only (they are never evaluated here), so the comparison
asks exactly one question: does adding group5 to the training context change the
ranking of the same held-out queries?
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_added_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
ARMS = ('base', 'plus')


def spearman(y, p):
    assert np.isfinite(y).all() and np.isfinite(p).all()
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    top20 = predicted[:20]
    return dict(spearman=spearman(y, p),
                top10_recall=float(len(set(actual[:k]) & set(predicted[:k])) / k),
                hits20=int(len(set(actual[:k]) & set(top20))),
                precision20=float(len(set(actual[:k]) & set(top20)) / 20),
                best10_regret=float(y[predicted[:10]].min() - y.min()),
                batch_mean=float(y[top20].mean()))


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    splits = read(POOLED / 'splits.json')
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        base_ids = base['candidate_id'].astype(str)
    with np.load(G5, allow_pickle=False) as extra_g:
        g_codes, g_extra = extra_g['codes'], extra_g['extra'].astype(np.float64)
        g_ids = extra_g['candidate_id'].astype(str)
        feature_ids = extra_g['feature_ids'].tolist()
    assert np.array_equal(base_ids, table.candidate_id.to_numpy(str))
    g_table = pd.read_csv(ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv',
                          encoding='utf-8-sig')
    g_table = g_table.sort_values('candidate_id').reset_index(drop=True)
    assert np.array_equal(g_ids, g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    assert len(codes) == len(extra) == len(y) == 3383 + 2361
    assert np.isfinite(extra).all() and np.isfinite(y).all()
    print(json.dumps(dict(rows=len(y), base=3383, group5=2361, feature_ids=feature_ids)), flush=True)

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    source_path = (identity / spec['source_path']).resolve(strict=True)
    weight_path = (identity / spec['weight_path']).resolve(strict=True)
    assert spec['package_version'] == '9.0.0'
    config = dict(stem2.FIXED, stem_features=str(G5),
                  source_path=str(source_path), weight_path=str(weight_path))
    summary = dict(tag=TAG, date='2026-11-23', rows=int(len(y)),
                   base_rows=3383, group5_rows=2361, arms=list(ARMS),
                   model='PFN_SUBOPT_STEM2_NATIVE (frozen P_B: TabPFN-3.5 native, C12 + NUPACK M/J, 8 views, FP32)',
                   test_policy='the shared 508 row test set of each saved pooled3383 split; group5 rows are context only',
                   feature_ids=feature_ids, metrics=[])
    started = time.perf_counter()
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        group = np.arange(3383, len(y), dtype=np.int64)
        inner = np.arange(len(context))
        for arm in ARMS:
            rows = context if arm == 'base' else np.concatenate([context, group])
            cell = OUT / 'cells' / f'{seed}_{arm}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, arm=arm, context_rows=int(len(rows)), test_rows=int(len(test)))
            if (cell / 'prediction.npy').exists():
                record.update(status='REUSED')
            else:
                try:
                    stem2.run(codes[rows], y[rows], codes[test], inner[:-1], inner[-1:], config, cell,
                              train_stem=extra[rows], test_stem=extra[test])
                    record.update(status='COMPLETED')
                except BaseException as error:
                    record.update(status='FAILED', error=repr(error), traceback=traceback.format_exc())
                    summary['metrics'].append(record)
                    write(OUT / 'summary.json', summary)
                    raise
            prediction = np.load(cell / 'prediction.npy')
            record.update(metrics(y[test], prediction, pid[test]))
            summary['metrics'].append(record)
            print(json.dumps({k: record[k] for k in ('seed', 'arm', 'spearman', 'top10_recall', 'hits20')}), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
