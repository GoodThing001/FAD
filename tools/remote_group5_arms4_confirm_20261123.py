"""Confirmation on a fresh split seed range: mean versus median versus q25.

The development comparison found that ranking by the predictive median raises the
top-20 hit count but lowers the global Spearman. That result was obtained after
looking at four statistics, so it needs an independent split range before it can
be reported as anything other than a candidate. This run rebuilds the same
source-stratified 70/15/15 partitions with a fresh seed range and repeats the
single fit per split.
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
from sklearn.model_selection import train_test_split
from scipy.stats import rankdata, pearsonr

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_model_arms4_confirm_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
STATISTICS = ('mean', 'median', 'q25')
SEED_START = 95113001
SPLITS = 30


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def top20_hits(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = set(np.lexsort((ids, y))[:k])
    predicted = np.lexsort((ids, p))[:20]
    return int(len(set(predicted) & actual))


def top10(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    return float(len(set(actual[:k]) & set(predicted[:k])) / k)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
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
    source = table.source.to_numpy(str)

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

    summary = dict(tag=TAG, date='2026-11-23', seed_start=SEED_START, splits=SPLITS,
                   statistics=list(STATISTICS), identity=identity_info, metrics=[])
    started = time.perf_counter()
    seeds = list(range(SEED_START, SEED_START + SPLITS))[:limit]
    for seed in seeds:
        train, rest = train_test_split(np.arange(len(table)), test_size=.30, random_state=seed,
                                       stratify=source)
        valid, test = train_test_split(rest, test_size=.5, random_state=seed + 100000,
                                       stratify=source[rest])
        assert not set(train) & set(valid) and not set(train) & set(test) and not set(valid) & set(test)
        rows = np.concatenate([np.sort(np.concatenate([train, valid])), group])
        cell = OUT / 'cells' / str(seed)
        cell.mkdir(parents=True, exist_ok=True)
        record = dict(seed=seed, context_rows=int(len(rows)), test_rows=int(len(test)))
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
            quantiles = np.asarray(full['quantiles'], dtype=np.float64)
            if quantiles.shape[0] != len(QUANTILES):
                quantiles = quantiles.T
            statistics = {'mean': np.asarray(full['mean'], dtype=np.float64),
                          'median': np.asarray(full['median'], dtype=np.float64),
                          'q25': quantiles[1]}
            np.savez(cell / 'statistics.npz', **statistics)
            del model
            torch.cuda.empty_cache()
            record.update(status='COMPLETED')
        for name in STATISTICS:
            record[name] = dict(spearman=spearman(y[test], statistics[name]),
                                top20_hits=top20_hits(y[test], statistics[name], pid[test]),
                                top10=top10(y[test], statistics[name], pid[test]))
        summary['metrics'].append(record)
        print(json.dumps(dict(seed=seed, mean=round(record['mean']['spearman'], 6),
                              median=round(record['median']['spearman'], 6))), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', splits=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
