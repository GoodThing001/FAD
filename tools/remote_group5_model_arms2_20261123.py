"""Two further model arms on the fixed data (no new labels, no new sequences).

R3  additive_prior   in-fold ridge on the 48 column one-hot + TabPFN/MJ on the
                     residual, prediction = ridge + residual model. The ridge fit
                     sees only the training context, so this is a modelling change,
                     not leakage.
R2  near_context     context = the 2875 pooled rows + only the group5 rows that sit
                     within two design-site changes of some pooled row (615 rows by
                     the exact neighbour accounting). Purely a training-side
                     selection that uses no test row and no label.

Both arms are compared with the current best cell (A8 on the full 5236 context)
over the same 30 saved splits.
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
from sklearn.linear_model import Ridge

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_model_arms2_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
ARMS = ('R3_additive_prior', 'R2_near_context')
RIDGE_ALPHA = 10.0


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
    onehot = np.eye(4, dtype=np.float64)[codes].reshape(len(codes), 48)

    # group5 rows within two design-site changes of some pooled row (label free)
    prior_code, group_code = codes[:3383], codes[3383:]
    near = np.full(len(group_code), 99, dtype=np.int16)
    for start in range(0, len(group_code), 256):
        piece = group_code[start:start + 256]
        near[start:start + 256] = (piece[:, None, :] != prior_code[None, :, :]).sum(axis=2).min(axis=1)
    near_rows = np.flatnonzero(near <= 2) + 3383
    print(json.dumps(dict(near_group5_rows=int(len(near_rows)), of=int(len(group_code)))), flush=True)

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

    summary = dict(tag=TAG, date='2026-11-23', arms=list(ARMS), ridge_alpha=RIDGE_ALPHA,
                   near_group5_rows=int(len(near_rows)), identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        pooled_train = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        full = np.concatenate([pooled_train, group])
        for arm in ARMS:
            rows = full if arm == 'R3_additive_prior' else np.concatenate([pooled_train, near_rows])
            cell = OUT / 'cells' / f'{seed}_{arm}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, arm=arm, context_rows=int(len(rows)))
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                if arm == 'R3_additive_prior':
                    ridge = Ridge(alpha=RIDGE_ALPHA).fit(onehot[rows], y[rows])
                    residual = y[rows] - ridge.predict(onehot[rows])
                    x = stem2.mixed_frame(codes[rows], extra[rows])
                    query = stem2.mixed_frame(codes[test], extra[test])
                    model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
                    model.fit(x, residual)
                    with torch.inference_mode():
                        correction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
                    prediction = ridge.predict(onehot[test]) + correction
                    del model
                    torch.cuda.empty_cache()
                else:
                    x = stem2.mixed_frame(codes[rows], extra[rows])
                    query = stem2.mixed_frame(codes[test], extra[test])
                    model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
                    model.fit(x, y[rows])
                    with torch.inference_mode():
                        prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
                    del model
                    torch.cuda.empty_cache()
                assert np.isfinite(prediction).all()
                np.save(cell / 'prediction.npy', prediction)
                record.update(status='COMPLETED')
            record.update(metrics(y[test], prediction, pid[test]))
            summary['metrics'].append(record)
            print(json.dumps({k: record[k] for k in ('seed', 'arm', 'spearman')}), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
