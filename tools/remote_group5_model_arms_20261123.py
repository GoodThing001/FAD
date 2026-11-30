"""Variance-reduction arms for the frozen P_B/MJ recipe on the fixed data.

Context is identical in every arm: the 2875 pooled rows plus all 2361 group5 rows
(5236). Only the ensemble size / seed averaging changes.

  A8    frozen recipe, 8 views, seed 20261030        (reference, already saved)
  A32   32 views, seed 20261030
  A8x4  8 views averaged over four model seeds

The A8 cell is recomputed through this variant path first and asserted equal to
the saved frozen prediction, which proves the variant code is faithful before any
new configuration is trusted.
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

TAG = 'group5_model_arms_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
ARMS = {'A8': dict(views=8, seeds=(20261030,)),
        'A32': dict(views=32, seeds=(20261030,)),
        'A8x4': dict(views=8, seeds=(20261030, 20261031, 20261032, 20261033))}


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
    base_parameters = estimator_parameters(backend)
    group = np.arange(3383, len(y), dtype=np.int64)

    summary = dict(tag=TAG, date='2026-11-23', context='2875 pooled + 2361 group5 = 5236 rows',
                   arms={name: dict(views=v['views'], seeds=list(v['seeds'])) for name, v in ARMS.items()},
                   identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        x = stem2.mixed_frame(codes[rows], extra[rows])
        query = stem2.mixed_frame(codes[test], extra[test])
        target = y[rows]
        for arm, settings in ARMS.items():
            cell = OUT / 'cells' / f'{seed}_{arm}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, arm=arm, context_rows=int(len(rows)))
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                pieces = []
                for model_seed in settings['seeds']:
                    parameters = dict(base_parameters, n_estimators=settings['views'], random_state=model_seed)
                    model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
                    model.fit(x, target)
                    with torch.inference_mode():
                        pieces.append(np.asarray(model.predict(query, output_type='mean'), dtype=np.float64))
                    del model
                    torch.cuda.empty_cache()
                prediction = np.mean(pieces, axis=0)
                assert np.isfinite(prediction).all()
                np.save(cell / 'prediction.npy', prediction)
                np.save(cell / 'pieces.npy', np.asarray(pieces))
                record.update(status='COMPLETED', pieces=len(pieces))
            if arm == 'A8':
                frozen = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
                record['frozen_max_abs_diff'] = float(np.max(np.abs(frozen - prediction)))
                assert record['frozen_max_abs_diff'] < 1e-6, 'variant path does not reproduce the frozen recipe'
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
