"""Local label smoothing on the design-site neighbourhood (arm L1 / L2).

The diagnosis showed that a single substitution changes the label by about 5.35
gbsa, nearly the size of the whole label spread. This arm denoises the *context*
labels only: each training row's target is replaced by a weighted mean of itself
and its design-site neighbours inside the same context. Test labels are never
touched and no test row is used to build the weights.

  L1  weights 1.0 for the row itself, 0.5 per distance-1 neighbour
  L2  weights 1.0 / 0.5 / 0.25 for distances 0 / 1 / 2

Everything else is the frozen P_B/MJ recipe on the same 5236 row context.
"""
import itertools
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

TAG = 'group5_model_arms3_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
ARMS = {'L1': (1,), 'L2': (1, 2)}
WEIGHTS = {0: 1.0, 1: 0.5, 2: 0.25}
VARIANTS = {
    1: [(sites, bases) for sites in itertools.combinations(range(12), 1)
        for bases in itertools.product(range(4), repeat=1)],
    2: [(sites, bases) for sites in itertools.combinations(range(12), 2)
        for bases in itertools.product(range(4), repeat=2)],
}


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


def neighbour_lists(context_code):
    """Context-local neighbour lists for distances 1 and 2, exact."""
    position = {bytes(row + 1): index for index, row in enumerate(context_code)}
    found = {1: [None] * len(context_code), 2: [None] * len(context_code)}
    for index, row in enumerate(context_code):
        for depth in (1, 2):
            hits = []
            for sites, bases in VARIANTS[depth]:
                candidate = row.copy()
                skip = False
                for site, base in zip(sites, bases):
                    if candidate[site] == base:
                        skip = True
                        break
                    candidate[site] = base
                if skip:
                    continue
                other = position.get(bytes(candidate + 1))
                if other is not None:
                    hits.append(other)
            found[depth][index] = hits
    return found


def smoothed(context_y, lists, depths):
    result = np.empty(len(context_y), dtype=np.float64)
    for index, value in enumerate(context_y):
        total = WEIGHTS[0] * value
        weight = WEIGHTS[0]
        for depth in depths:
            for other in lists[depth][index]:
                total += WEIGHTS[depth] * context_y[other]
                weight += WEIGHTS[depth]
        result[index] = total / weight
    return result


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

    summary = dict(tag=TAG, date='2026-11-23', arms={name: list(d) for name, d in ARMS.items()},
                   weights={str(k): v for k, v in WEIGHTS.items()}, identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in (splits if limit is None else splits[:limit]):
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.sort(np.concatenate([np.asarray(split['train'] + split['valid'], dtype=np.int64), group]))
        context_code = codes[rows]
        context_y = y[rows]
        lists = neighbour_lists(context_code)
        x = stem2.mixed_frame(context_code, extra[rows])
        query = stem2.mixed_frame(codes[test], extra[test])
        for arm, depths in ARMS.items():
            cell = OUT / 'cells' / f'{seed}_{arm}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, arm=arm, context_rows=int(len(rows)))
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                target = smoothed(context_y, lists, depths)
                np.save(cell / 'smoothed_target.npy', target)
                record['target_std'] = float(target.std())
                model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
                model.fit(x, target)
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
