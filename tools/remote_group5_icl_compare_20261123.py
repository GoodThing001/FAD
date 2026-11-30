"""Cross-model check: TabICLv2(P12+MJ) on the same two arms as the PFN comparison.

If a completely different in-context learner shows the same small gain from the
group5 batch, the limitation is the data, not the model. Same 30 saved splits,
same 508 row test sets, same context definition as ``group5_added_20261123``.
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

from scripts.reproduction.spearman055_20261110.common import read, write
from scripts.reproduction import pooled3383_tabicl_20261113 as icl

TAG = 'group5_icl_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
ARMS = ('base', 'plus')


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    hit = len(set(actual[:k]) & set(predicted[:20]))
    return dict(spearman=spearman(y, p),
                top10_recall=float(len(set(actual[:k]) & set(predicted[:k])) / k),
                hits20=int(hit), precision20=float(hit / 20),
                best10_regret=float(y[predicted[:10]].min() - y.min()),
                batch_mean=float(y[predicted[:20]].mean()))


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    splits = read(POOLED / 'splits.json')
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float32)
        base_ids = base['candidate_id'].astype(str)
    with np.load(G5, allow_pickle=False) as extra_g:
        g_codes, g_extra = extra_g['codes'], extra_g['extra'].astype(np.float32)
        g_ids = extra_g['candidate_id'].astype(str)
    assert np.array_equal(base_ids, table.candidate_id.to_numpy(str))
    g_table = pd.read_csv(ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv',
                          encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    assert np.array_equal(g_ids, g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    numeric = np.column_stack((np.eye(4, dtype=np.float32)[codes].reshape(len(codes), 48), extra)).astype(np.float32)
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    assert numeric.shape == (5744, 50)

    p = read(icl.CONFIG)['protocol']
    icl.OUT = OUT
    runtime = icl.Runtime(p)
    summary = dict(tag=TAG, date='2026-11-23', rows=int(len(y)), arms=list(ARMS),
                   model='TabICLv2 (P12 48 one-hot + NUPACK M/J), 8 native views, FP32, model seed 20261030',
                   test_policy='shared 508 row test set of each saved pooled3383 split',
                   metrics=[])
    started = time.perf_counter()
    group = np.arange(3383, len(y), dtype=np.int64)
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        for arm in ARMS:
            rows = context if arm == 'base' else np.concatenate([context, group])
            cell = OUT / 'cells' / f'{seed}_{arm}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, arm=arm, context_rows=int(len(rows)), test_rows=int(len(test)))
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                estimator = runtime.fit(numeric[rows], y[rows], p['model_seed'])
                prediction = runtime.predict(estimator, numeric[test])[0]
                del estimator
                runtime.torch.cuda.empty_cache()
                np.save(cell / 'prediction.npy', prediction)
                record.update(status='COMPLETED')
            assert np.isfinite(prediction).all() and prediction.shape == (len(test),)
            record.update(metrics(y[test], prediction, pid[test]))
            summary['metrics'].append(record)
            print(json.dumps({k: record[k] for k in ('seed', 'arm', 'spearman', 'top10_recall')}), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
