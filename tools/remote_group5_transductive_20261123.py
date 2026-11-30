"""Transductive context selection: keep only group5 rows near the test set.

For each split the context is the 2875 pooled rows plus the group5 rows that lie
within radius 2 or 3 design-site changes of *some test row* (union over the 508
queries). This uses test features only, never labels, and asks whether a smaller,
query-adapted context ranks better than dumping all 2361 rows in.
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

TAG = 'group5_transductive_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
RADII = (2, 3)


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
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    g_table = pd.read_csv(G5_INPUT, encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str), table.candidate_id.to_numpy(str))
    with np.load(G5, allow_pickle=False) as group_features:
        g_codes, g_extra = group_features['codes'], group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str), g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    splits = read(POOLED / 'splits.json')[:limit]

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    backend, identity_info = _load_backend(dict(
        source_path=str((identity / spec['source_path']).resolve(strict=True)),
        weight_path=str((identity / spec['weight_path']).resolve(strict=True))))
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parameters = estimator_parameters(backend)

    summary = dict(tag=TAG, date='2026-11-23', radii=list(RADII), splits=limit,
                   selection='group5 rows within the given radius of some test row (test features only)',
                   identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        pooled_train = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        reference = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
        distance = (codes[test][:, None, :] != codes[None, 3383:, :]).sum(axis=2)
        for radius in RADII:
            keep = np.flatnonzero(distance.min(axis=0) <= radius) + 3383
            rows = np.concatenate([pooled_train, keep])
            cell = OUT / 'cells' / f'{seed}_r{radius}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, radius=radius, context_rows=int(len(rows)),
                          group5_rows=int(len(keep)))
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                x = stem2.mixed_frame(codes[rows], extra[rows])
                query = stem2.mixed_frame(codes[test], extra[test])
                model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
                model.fit(x, y[rows])
                with torch.inference_mode():
                    prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
                del model
                torch.cuda.empty_cache()
                np.save(cell / 'prediction.npy', prediction)
                record.update(status='COMPLETED')
            record.update(metrics(y[test], prediction, pid[test]))
            record['frozen_spearman'] = spearman(y[test], reference)
            summary['metrics'].append(record)
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    records = summary['metrics']
    generator = np.random.default_rng(2026112324)
    summary['contrasts'] = {}
    for radius in RADII:
        subset = [r for r in records if r['radius'] == radius]
        delta = np.asarray([r['spearman'] for r in subset]) - np.asarray([r['frozen_spearman'] for r in subset])
        index = generator.integers(0, len(delta), (20000, len(delta)))
        low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
        summary['contrasts'][str(radius)] = dict(
            group5_rows_mean=float(np.mean([r['group5_rows'] for r in subset])),
            spearman_mean=float(np.mean([r['spearman'] for r in subset])),
            delta_mean=float(delta.mean()), low=float(low), high=float(high),
            wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()))
    summary['frozen_mean'] = float(np.mean([r['frozen_spearman'] for r in records]))
    summary['status'] = 'COMPLETE'
    summary['wall_seconds'] = time.perf_counter() - started
    write(OUT / 'summary.json', summary)
    for radius in RADII:
        item = summary['contrasts'][str(radius)]
        print('radius %d  kept %.0f rows  Sp %.6f  dSp %+.6f [%+.6f,%+.6f] W/L %d/%d' % (
            radius, item['group5_rows_mean'], item['spearman_mean'], item['delta_mean'],
            item['low'], item['high'], item['wins'], item['losses']))


if __name__ == '__main__':
    main()
