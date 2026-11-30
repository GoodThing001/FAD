"""Two mechanism-driven arms: A-family residualisation and self-distillation.

resid_A     centre the context labels on their A-fragment family mean (smoothed
            towards the context mean) and let the model learn the within-family
            deviation; the prediction adds the query's family mean back. Unseen
            families fall back to the context mean.

pseudo3000  self-distillation: fit once, label 3000 single mutants of context rows
            with the model's own prediction, append them to the context, refit.

Both are scored against the frozen cell on the same splits.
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

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_arms5_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
A_SITES = (115, 116, 117, 118, 119)
ALPHABET = np.asarray(list('ACGU'))
LAMBDA = 10.0
PSEUDO_ROWS = 3000
VARIANTS = ('resid_A', 'pseudo3000')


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


def a_keys(codes):
    indices = [POSITIONS.index(site) for site in A_SITES]
    return [''.join(ALPHABET[code[i]] for i in indices) for code in codes]


def family_means(keys, values, fallback):
    totals, counts = defaultdict(float), defaultdict(int)
    for key, value in zip(keys, values):
        totals[key] += float(value)
        counts[key] += 1
    return {key: (totals[key] + LAMBDA * fallback) / (counts[key] + LAMBDA) for key in totals}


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
        assert np.array_equal(group_features['candidate_id'].astype(str), g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    splits = read(POOLED / 'splits.json')[:limit]
    group = np.arange(3383, len(y), dtype=np.int64)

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

    def fit_predict(code_matrix, extra_matrix, train_rows, target, test_rows):
        x = stem2.mixed_frame(code_matrix[train_rows], extra_matrix[train_rows])
        query = stem2.mixed_frame(code_matrix[test_rows], extra_matrix[test_rows])
        model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
        model.fit(x, target)
        with torch.inference_mode():
            prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
        del model
        torch.cuda.empty_cache()
        return prediction

    summary = dict(tag=TAG, date='2026-11-23', variants=variants, splits=limit,
                   a_lambda=LAMBDA, pseudo_rows=PSEUDO_ROWS, identity=identity_info, metrics=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        reference = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
        for variant in variants:
            cell = OUT / 'cells' / f'{seed}_{variant}'
            cell.mkdir(parents=True, exist_ok=True)
            record = dict(seed=seed, variant=variant, frozen_spearman=spearman(y[test], reference))
            if (cell / 'prediction.npy').exists():
                prediction = np.load(cell / 'prediction.npy')
                record.update(status='REUSED')
            else:
                if variant == 'resid_A':
                    fallback = float(y[rows].mean())
                    context_keys = a_keys(codes[rows])
                    means = family_means(context_keys, y[rows], fallback)
                    centred = np.asarray([y[row] - means[key] for row, key in zip(rows, context_keys)])
                    deviation = fit_predict(codes, extra, rows, centred, test)
                    query_keys = a_keys(codes[test])
                    test_means = np.asarray([means.get(key, fallback) for key in query_keys])
                    prediction = test_means + deviation
                    record['unseen_fraction'] = float(np.mean([key not in means for key in query_keys]))
                else:
                    first = fit_predict(codes, extra, rows, y[rows], test)
                    generator = np.random.default_rng([seed, 2026112318])
                    base_rows = generator.choice(rows, size=PSEUDO_ROWS, replace=True)
                    sites = generator.integers(0, 12, size=PSEUDO_ROWS)
                    bases = generator.integers(0, 4, size=PSEUDO_ROWS)
                    pseudo_codes = codes[base_rows].copy()
                    pseudo_codes[np.arange(PSEUDO_ROWS), sites] = bases
                    pseudo_index = len(codes) + np.arange(PSEUDO_ROWS)
                    codes_extended = np.vstack([codes, pseudo_codes])
                    extra_extended = np.vstack([extra, extra[base_rows]])
                    pseudo_prediction = fit_predict(codes_extended, extra_extended, rows, y[rows], pseudo_index)
                    extended_train = np.concatenate([rows, pseudo_index])
                    extended_target = np.concatenate([y[rows], pseudo_prediction])
                    prediction = fit_predict(codes_extended, extra_extended, extended_train,
                                             extended_target, test)
                    record['pseudo_label_std'] = float(np.std(pseudo_prediction))
                np.save(cell / 'prediction.npy', prediction)
                record.update(status='COMPLETED')
            record.update(metrics(y[test], prediction, pid[test]))
            summary['metrics'].append(record)
            print(json.dumps(dict(seed=seed, variant=variant, spearman=round(record['spearman'], 6),
                                  frozen=round(record['frozen_spearman'], 6))), flush=True)
            write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started,
                                     status='COMPLETE', n_cells=len(summary['metrics'])))
    print(json.dumps(dict(status='COMPLETE', cells=len(summary['metrics']),
                          wall_seconds=time.perf_counter() - started)))


if __name__ == '__main__':
    main()
