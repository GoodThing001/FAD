"""Ranking statistic from the predictive distribution (arm Q).

TabPFN returns a full predictive distribution; the frozen recipe ranks by its
mean. With a noisy, rough target, a different functional of the same distribution
may rank better. One fit per split returns mean/median/quantiles, then each
statistic is scored separately. No new fit is needed per statistic.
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
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_model_arms4_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
STATISTICS = ('mean', 'median', 'q10', 'q25', 'q75')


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
    backend, identity_info = _load_backend(config)
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parameters = estimator_parameters(backend)
    group = np.arange(3383, len(y), dtype=np.int64)

    summary = dict(tag=TAG, date='2026-11-23', statistics=list(STATISTICS), quantiles=QUANTILES,
                   identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        cell = OUT / 'cells' / str(seed)
        cell.mkdir(parents=True, exist_ok=True)
        record = dict(seed=seed, context_rows=int(len(rows)))
        if (cell / 'statistics.npz').exists():
            saved = np.load(cell / 'statistics.npz')
            statistics = {name: saved[name] for name in STATISTICS}
            record.update(status='REUSED')
        else:
            x = stem2.mixed_frame(codes[rows], extra[rows])
            query = stem2.mixed_frame(codes[test], extra[test])
            model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
            model.fit(x, y[rows])
            with torch.inference_mode():
                full = model.predict(query, output_type='full', quantiles=QUANTILES)
            mean = np.asarray(full['mean'], dtype=np.float64)
            median = np.asarray(full['median'], dtype=np.float64)
            quantiles = np.asarray(full['quantiles'], dtype=np.float64)
            assert quantiles.shape[0] == len(QUANTILES) or quantiles.shape[-1] == len(QUANTILES)
            if quantiles.shape[0] != len(QUANTILES):
                quantiles = quantiles.T
            statistics = {'mean': mean, 'median': median,
                          'q10': quantiles[0], 'q25': quantiles[1], 'q75': quantiles[3]}
            np.savez(cell / 'statistics.npz', **statistics)
            del model
            torch.cuda.empty_cache()
            record.update(status='COMPLETED')
        for name in STATISTICS:
            values = metrics(y[test], statistics[name], pid[test])
            summary['metrics'].append(dict(seed=seed, statistic=name, **values))
            print(json.dumps(dict(seed=seed, statistic=name, spearman=round(values['spearman'], 6))), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
