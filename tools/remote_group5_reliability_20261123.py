"""How reproducible is the model's signal? Split-half reliability on the fixed data.

Two models are fitted on two disjoint halves of the context and scored on the same
508 row test set. Their agreement bounds how much of the prediction is reproducible
signal rather than data noise, which is what caps any further modelling gain.

  half models       each ~2618 context rows (half of 5236)
  full model        the saved frozen prediction on 5236 rows
  reference truth   the same 508 test labels, never used for fitting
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

TAG = 'group5_relsplit_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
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
    splits = read(POOLED / 'splits.json')[:limit]
    group = np.arange(3383, len(y), dtype=np.int64)

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    config = dict(stem2.FIXED, stem_features=str(G5),
                  source_path=str((identity / spec['source_path']).resolve(strict=True)),
                  weight_path=str((identity / spec['weight_path']).resolve(strict=True)))
    backend, identity_info = _load_backend(config)
    torch = backend.torch
    torch.set_num_threads(1)
    backend_namespace = backend
    parameters = estimator_parameters(backend)
    summary = dict(tag=TAG, date='2026-11-23', identity=identity_info, records=[])

    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.concatenate([np.asarray(split['train'] + split['valid'], dtype=np.int64), group]))
        full_prediction = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
        order = np.random.default_rng(seed).permutation(len(context))
        halves = [np.sort(context[order[:len(order) // 2]]), np.sort(context[order[len(order) // 2:]])]
        predictions = []
        for half_index, rows in enumerate(halves):
            cell = OUT / 'cells' / f'{seed}_{half_index}'
            cell.mkdir(parents=True, exist_ok=True)
            if (cell / 'prediction.npy').exists():
                predictions.append(np.load(cell / 'prediction.npy'))
                continue
            x = stem2.mixed_frame(codes[rows], extra[rows])
            query = stem2.mixed_frame(codes[test], extra[test])
            model = backend_namespace.Regressor.create_default_for_version(
                backend_namespace.ModelVersion.V3_5, **parameters)
            model.fit(x, y[rows])
            with torch.inference_mode():
                prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
            del model
            torch.cuda.empty_cache()
            np.save(cell / 'prediction.npy', prediction)
            predictions.append(prediction)
        agreement = spearman(predictions[0], predictions[1])
        summary['records'].append(dict(seed=seed, half_rows=int(len(halves[0])),
                                       half0_spearman=spearman(y[test], predictions[0]),
                                       half1_spearman=spearman(y[test], predictions[1]),
                                       full_spearman=spearman(y[test], full_prediction),
                                       half_agreement=agreement))
        print(json.dumps({k: round(v, 6) if isinstance(v, float) else v
                          for k, v in summary['records'][-1].items()}), flush=True)
        write(OUT / 'summary.json', summary)
    records = summary['records']
    summary['means'] = {key: float(np.mean([r[key] for r in records]))
                        for key in ('half0_spearman', 'half1_spearman', 'full_spearman', 'half_agreement')}
    summary['status'] = 'COMPLETE'
    write(OUT / 'summary.json', summary)
    print(json.dumps(summary['means'], indent=1))


if __name__ == '__main__':
    main()
