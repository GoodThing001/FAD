"""Hierarchical fragment target encodings as extra features (screen).

For every context row the mean label of each fragment level is computed
leave-one-out inside the context; for a query row the full context mean is used.
Smoothing lambda=10 towards the context mean keeps sparse levels from exploding.

Levels: A=115-119, A1=115-117, A2=118-119, B=133-139, B1=133-135, B2=136-139.
Counts of matching context rows are appended too, so the model can tell a
well-supported level from a thin one. No test label is ever used.
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_screen_targetenc_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
ALPHABET = np.asarray(list('ACGU'))
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
LEVELS = {'A': (115, 116, 117, 118, 119), 'A1': (115, 116, 117), 'A2': (118, 119),
          'B': (133, 134, 135, 136, 137, 138, 139), 'B1': (133, 134, 135), 'B2': (136, 137, 138, 139)}
LAMBDA = 10.0
VARIANTS = ('c12_mj_te', 'c12_mj_te_count')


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


def level_keys(codes):
    output = {}
    for name, sites in LEVELS.items():
        indices = [POSITIONS.index(site) for site in sites]
        output[name] = [''.join(ALPHABET[code[i]] for i in indices) for code in codes]
    return output


def encodings(context_keys, context_y, query_keys, context_mean):
    context_features, query_features = {}, {}
    for name in LEVELS:
        totals, counts = defaultdict(float), defaultdict(int)
        for key, value in zip(context_keys[name], context_y):
            totals[key] += float(value)
            counts[key] += 1
        total_all = sum(totals.values())
        count_all = sum(counts.values())
        context_values, context_counts = [], []
        for key, value in zip(context_keys[name], context_y):
            total = totals[key] - float(value)
            count = counts[key] - 1
            context_values.append((total + LAMBDA * context_mean) / (count + LAMBDA))
            context_counts.append(float(count))
        for key in query_keys[name]:
            total = totals.get(key, 0.0)
            count = counts.get(key, 0)
            query_values_total = total
            query_features.setdefault(name, []).append(
                (query_values_total + LAMBDA * context_mean) / (count + LAMBDA))
            query_features.setdefault(name + '_count', []).append(float(count))
        context_features[name] = context_values
        context_features[name + '_count'] = context_counts
    return context_features, query_features


def frame(codes, extra, keys, encoded, with_count):
    columns = {}
    for index, position in enumerate(POSITIONS):
        columns[f'C{position}'] = pd.Series(ALPHABET[codes[:, index]], dtype='string')
    columns['subopt_proxy_mass_gap1'] = extra[:, 0]
    columns['subopt_wt_stem_00'] = extra[:, 1]
    for name in LEVELS:
        columns['te_' + name] = np.asarray(encoded[name], dtype=np.float64)
        if with_count:
            columns['cnt_' + name] = np.asarray(encoded[name + '_count'], dtype=np.float64)
    categorical = [f'C{position}' for position in POSITIONS]
    return pd.DataFrame(columns), [list(columns).index(name) for name in categorical]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    variants = sys.argv[2].split(',') if len(sys.argv) > 2 else list(VARIANTS)
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    g_table = pd.read_csv(G5_INPUT, encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str), table.candidate_id.to_numpy(str))
    with np.load(G5, allow_pickle=False) as group_features:
        g_codes, g_extra = group_features['codes'], group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str),
                              g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    splits = read(POOLED / 'splits.json')[:limit]
    group_index = np.arange(3383, len(y), dtype=np.int64)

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

    summary = dict(tag=TAG, date='2026-11-23', variants=variants, splits=limit, smoothing_lambda=LAMBDA,
                   levels={k: list(v) for k, v in LEVELS.items()}, identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)),
                               group_index])
        context_keys = level_keys(codes[rows])
        query_keys = level_keys(codes[test])
        context_mean = float(y[rows].mean())
        context_encoded, query_encoded = encodings(context_keys, y[rows], query_keys, context_mean)
        for variant in variants:
            cell = OUT / 'cells' / f'{seed}_{variant}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, variant=variant)
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                with_count = variant.endswith('count')
                x, categorical = frame(codes[rows], extra[rows], context_keys, context_encoded, with_count)
                query, _ = frame(codes[test], extra[test], query_keys, query_encoded, with_count)
                model = backend.Regressor.create_default_for_version(
                    backend.ModelVersion.V3_5, **dict(parameters, categorical_features_indices=categorical))
                model.fit(x, y[rows])
                with torch.inference_mode():
                    prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
                del model
                torch.cuda.empty_cache()
                assert np.isfinite(prediction).all()
                np.save(cell / 'prediction.npy', prediction)
                record.update(status='COMPLETED', columns=int(x.shape[1]))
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
