"""Target transform aligned with the metric: fit on within-context ranks.

Spearman only looks at the ordering, and the statistic that is optimal for an
ordering criterion is the conditional rank (probability-integral transform), not
the conditional mean of the raw value. This arm replaces the context target by its
normal-score or uniform-score rank inside the context, fits the same frozen model,
and ranks the predictions.

  rank_normal  z-score of the within-context rank (van der Waerden scores)
  rank_uniform rank scaled to (0,1)

Only context labels are used to build the ranks. The test labels are never seen.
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
from scipy.stats import rankdata, pearsonr, norm

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_targetrank_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
VARIANTS = ('rank_normal', 'rank_uniform')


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


def scores(values, kind):
    order = rankdata(values, method='average')
    scaled = (order - 0.5) / len(order)
    if kind == 'rank_normal':
        return norm.ppf(scaled)
    return scaled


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

    summary = dict(tag=TAG, date='2026-11-23', variants=list(VARIANTS), splits=limit,
                   identity=identity_info, records=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        reference = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
        record = dict(seed=seed, frozen_spearman=spearman(y[test], reference),
                      frozen_hits20=metrics(y[test], reference, pid[test])['hits20'])
        x = stem2.mixed_frame(codes[rows], extra[rows])
        query = stem2.mixed_frame(codes[test], extra[test])
        for variant in VARIANTS:
            target = scores(y[rows], variant)
            model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
            model.fit(x, target)
            with torch.inference_mode():
                prediction = np.asarray(model.predict(query, output_type='mean'), dtype=np.float64)
            del model
            torch.cuda.empty_cache()
            values = metrics(y[test], prediction, pid[test])
            record[variant + '_spearman'] = values['spearman']
            record[variant + '_hits20'] = values['hits20']
        summary['records'].append(record)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    records = summary['records']
    generator = np.random.default_rng(2026112321)
    summary['contrasts'] = {}
    for variant in VARIANTS:
        delta = np.asarray([r[variant + '_spearman'] for r in records]) - np.asarray([r['frozen_spearman'] for r in records])
        index = generator.integers(0, len(delta), (20000, len(delta)))
        low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
        summary['contrasts'][variant] = dict(
            spearman_mean=float(np.mean([r[variant + '_spearman'] for r in records])),
            delta_mean=float(delta.mean()), low=float(low), high=float(high),
            wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()),
            hits20_mean=float(np.mean([r[variant + '_hits20'] for r in records])))
    summary['frozen_mean'] = float(np.mean([r['frozen_spearman'] for r in records]))
    summary['status'] = 'COMPLETE'
    write(OUT / 'summary.json', summary)
    for variant in VARIANTS:
        item = summary['contrasts'][variant]
        print('%-12s Sp %.6f dSp %+.6f [%+.6f,%+.6f] W/L %d/%d hits20 %.3f' % (
            variant, item['spearman_mean'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['losses'], item['hits20_mean']))


if __name__ == '__main__':
    main()
