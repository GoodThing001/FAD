"""Screening harness for representation / model variants on the fixed data.

One cell = one (variant, split) fit with the frozen TabPFN-3.5 backend. Variants
differ only in the feature representation handed to the same model, so a win or a
loss is attributable to the representation.

Variants
  c12         12 design-site categorical columns only
  c12_mj      + the two frozen NUPACK M/J columns            (current mainline)
  c12_ab      + two extra categorical columns: the A (115-119) and B (133-139)
               fragment identities as tokens
  c12_mj_ab   + both of the above
  c12_mj_ab8  c12_mj_ab plus four B-subfragment tokens (133-135, 136-139,
              115-117, 118-119) that make the within-fragment interaction
              structure explicit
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

from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_screen_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
ALPHABET = np.asarray(list('ACGU'))
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
CODES = {'A': (115, 116, 117, 118, 119), 'B': (133, 134, 135, 136, 137, 138, 139),
         'B1': (133, 134, 135), 'B2': (136, 137, 138, 139),
         'A1': (115, 116, 117), 'A2': (118, 119)}
VARIANTS = ('c12', 'c12_mj', 'c12_ab', 'c12_mj_ab', 'c12_mj_ab8')
EXTRA_TOKENS = {'c12': (), 'c12_mj': (), 'c12_ab': ('A', 'B'),
                'c12_mj_ab': ('A', 'B'), 'c12_mj_ab8': ('A', 'B', 'B1', 'B2', 'A1', 'A2')}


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


def frame(codes, extra, variant):
    columns = {}
    for index, position in enumerate(POSITIONS):
        columns[f'C{position}'] = pd.Series(ALPHABET[codes[:, index]], dtype='string')
    if variant.endswith('mj') or variant.endswith('mj_ab') or variant.endswith('mj_ab8'):
        columns['subopt_proxy_mass_gap1'] = extra[:, 0]
        columns['subopt_wt_stem_00'] = extra[:, 1]
    for token in EXTRA_TOKENS[variant]:
        sites = CODES[token]
        indices = [POSITIONS.index(site) for site in sites]
        columns[token] = pd.Series([''.join(ALPHABET[code[i]] for i in indices) for code in codes],
                                   dtype='string')
    result = pd.DataFrame(columns)
    categorical = [name for name in columns if name.startswith(('C', 'A', 'B'))]
    return result, [list(result.columns).index(name) for name in categorical]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    variants = sys.argv[2].split(',') if len(sys.argv) > 2 else list(VARIANTS)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    splits = read(POOLED / 'splits.json')[:limit]
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        codes = np.vstack([base['codes'], np.load(G5)['codes']])
        extra = np.vstack([base['extra'].astype(np.float64), np.load(G5)['extra'].astype(np.float64)])
        assert np.array_equal(base['candidate_id'].astype(str), table.candidate_id.to_numpy(str))
    g_table = pd.read_csv(ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv',
                          encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    assert len(codes) == 5744 and np.isfinite(extra).all()

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    config = dict(source_path=str((identity / spec['source_path']).resolve(strict=True)),
                  weight_path=str((identity / spec['weight_path']).resolve(strict=True)))
    backend, identity_info = _load_backend(config)
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parameters = estimator_parameters(backend)
    group = np.arange(3383, len(y), dtype=np.int64)

    summary = dict(tag=TAG, date='2026-11-23', variants=variants, splits=limit, identity=identity_info,
                   sample_definition='context = 2875 pooled + 2361 group5; test = the saved 508 row split',
                   metrics=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        for variant in variants:
            cell = OUT / 'cells' / f'{seed}_{variant}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, variant=variant)
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                x, categorical = frame(codes[rows], extra[rows], variant)
                query, _ = frame(codes[test], extra[test], variant)
                settings = dict(parameters, categorical_features_indices=categorical)
                model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **settings)
                model.fit(x, y[rows])
                with torch.inference_mode():
                    prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
                del model
                torch.cuda.empty_cache()
                assert np.isfinite(prediction).all()
                np.save(cell / 'prediction.npy', prediction)
                record.update(status='COMPLETED', columns=int(x.shape[1]))
            if variant == 'c12_mj':
                frozen = np.load(ROOT / 'reports/spearman055_20261110/group5_added_20261123/cells'
                                 / f'{seed}_plus' / 'prediction.npy')
                record['frozen_max_abs_diff'] = float(np.max(np.abs(frozen - prediction)))
                assert record['frozen_max_abs_diff'] < 1e-6, 'screening path must reproduce the frozen cell'
            record.update(metrics(y[test], prediction, pid[test]))
            summary['metrics'].append(record)
            print(json.dumps(dict(seed=seed, variant=variant, spearman=round(record['spearman'], 6),
                                  hits20=record['hits20'])), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
