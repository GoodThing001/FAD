"""Two arms aimed at the new acceptance metrics.

arm P  elite-probability rule (targets A1)
       One fit; ask TabPFN for a dense quantile grid; convert it into
       P(y <= t) with t = the 10th percentile of the *context* labels, and rank by
       that probability. This is the decision rule that maximises expected hits for
       a target set, unlike the median which only tracks the centre.

arm W  D0-weighted context (targets A2)
       Duplicate the D0 rows of the context so the prior leans towards the D0
       fragment distribution. TabPFN has no sample weights, so reweighting is done
       by replication. Only features and context rows are touched.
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

TAG = 'group5_accept_arms_20261124'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
STATS_DEV = ROOT / 'reports/spearman055_20261110/group5_model_arms4_20261123/cells'
GRID = [round(0.005 * index, 3) for index in range(1, 200)]
TAKE = 20


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def batch_hits(y, score, ids, take=TAKE, lower_is_better=True):
    k = int(np.ceil(len(y) / 10))
    actual = set(np.lexsort((ids, y))[:k])
    order = np.lexsort((ids, score if lower_is_better else -score))
    return int(len(set(order[:take]) & actual))


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    arms = sys.argv[2].split(',') if len(sys.argv) > 2 else ['P', 'W']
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
    source = np.concatenate([table.source.to_numpy(str), np.asarray(['G5'] * len(g_table))])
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

    summary = dict(tag=TAG, date='2026-11-24', arms=arms, splits=limit, elite_rule=dict(take=TAKE),
                   grid_levels=len(GRID), identity=identity_info, records=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        pooled_train = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        context = np.concatenate([pooled_train, group])
        reference = np.load(STATS_DEV / str(seed) / 'statistics.npz')
        base_mean, base_median = reference['mean'], reference['median']
        d0 = source[test] == 'D0'
        record = dict(seed=seed,
                      baseline_global=spearman(y[test], base_mean),
                      baseline_d0=spearman(y[test][d0], base_mean[d0]),
                      baseline_hits20_median=batch_hits(y[test], base_median, pid[test]),
                      baseline_hits20_mean=batch_hits(y[test], base_mean, pid[test]))
        x = stem2.mixed_frame(codes[context], extra[context])
        query = stem2.mixed_frame(codes[test], extra[test])
        if 'P' in arms:
            model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
            model.fit(x, y[context])
            with torch.inference_mode():
                quantiles = np.asarray(model.predict(query, output_type='quantiles', quantiles=GRID),
                                       dtype=np.float64)
            del model
            torch.cuda.empty_cache()
            if quantiles.shape[0] != len(GRID):
                quantiles = quantiles.T
            threshold = float(np.quantile(y[context], 0.10))
            probability = np.asarray([np.interp(threshold, quantiles[:, row], GRID)
                                      for row in range(quantiles.shape[1])])
            record['P_hits20'] = batch_hits(y[test], probability, pid[test], lower_is_better=False)
            record['P_global'] = spearman(y[test], -probability)
            record['P_d0'] = spearman(y[test][d0], -probability[d0])
        if 'W' in arms:
            d0_rows = context[source[context] == 'D0']
            weighted = np.concatenate([context, d0_rows])
            xw = stem2.mixed_frame(codes[weighted], extra[weighted])
            model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
            model.fit(xw, y[weighted])
            with torch.inference_mode():
                full = model.predict(query, output_type='full', quantiles=[0.5])
            weighted_mean = np.asarray(full['mean'], dtype=np.float64)
            weighted_median = np.asarray(full['median'], dtype=np.float64)
            del model
            torch.cuda.empty_cache()
            record['W_global'] = spearman(y[test], weighted_mean)
            record['W_d0'] = spearman(y[test][d0], weighted_mean[d0])
            record['W_hits20_median'] = batch_hits(y[test], weighted_median, pid[test])
            record['W_context_rows'] = int(len(weighted))
        summary['records'].append(record)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    records = summary['records']
    generator = np.random.default_rng(2026112327)

    def paired(base_key, other_key, label):
        delta = np.asarray([r[other_key] for r in records], float) - np.asarray([r[base_key] for r in records], float)
        index = generator.integers(0, len(delta), (20000, len(delta)))
        low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
        summary.setdefault('contrasts', {})[label] = dict(
            mean_base=float(np.mean([r[base_key] for r in records])),
            mean_other=float(np.mean([r[other_key] for r in records])),
            delta_mean=float(delta.mean()), low=float(low), high=float(high),
            wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
            losses=int((delta < -1e-12).sum()))
        print('%-22s base %.4f other %.4f  delta %+.4f [%+.4f,%+.4f] W/T/L %d/%d/%d' % (
            label, summary['contrasts'][label]['mean_base'], summary['contrasts'][label]['mean_other'],
            delta.mean(), low, high, summary['contrasts'][label]['wins'],
            summary['contrasts'][label]['ties'], summary['contrasts'][label]['losses']))

    if 'P' in arms:
        paired('baseline_hits20_median', 'P_hits20', 'P hits20 vs median')
        paired('baseline_global', 'P_global', 'P global vs mean')
        paired('baseline_d0', 'P_d0', 'P D0 vs mean')
    if 'W' in arms:
        paired('baseline_d0', 'W_d0', 'W D0 vs mean')
        paired('baseline_global', 'W_global', 'W global vs mean')
        paired('baseline_hits20_median', 'W_hits20_median', 'W hits20 vs median')
    summary['status'] = 'COMPLETE'
    summary['wall_seconds'] = time.perf_counter() - started
    write(OUT / 'summary.json', summary)
    print(json.dumps(dict(status='COMPLETE', splits=len(records), wall_seconds=summary['wall_seconds'])))


if __name__ == '__main__':
    main()
