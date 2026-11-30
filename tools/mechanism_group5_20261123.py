"""Why is the group5 gain small? Local mechanism analysis, no model call.

1. Label roughness: mean absolute gbsa difference of sequence pairs by design-site
   Hamming distance (random pairs, full 5744 pool).
2. Local densification: for every test row of the 30 saved splits, the nearest
   design-site distance to the base context and to the base + group5 context.
3. Where the gain sits: paired Spearman change stratified by whether the row set
   around the query actually got denser (uses the saved predictions only).
4. 1-NN reference: how much a nearest-neighbour-on-the-12-sites predictor scores,
   as a lower-bound sanity check against the fitted model.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/group5_added_model_20261123'
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def nearest(array, reference, block=2_000_000):
    chunk = max(1, block // max(1, reference.shape[0]))
    out = np.empty(array.shape[0], dtype=np.int16)
    for start in range(0, array.shape[0], chunk):
        piece = array[start:start + chunk]
        out[start:start + chunk] = (piece[:, None, :] != reference[None, :, :]).sum(axis=2).min(axis=1)
    return out


def main():
    table = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    sequences = [r['Sequence'] for r in table] + [r['Sequence'] for r in group]
    y = np.asarray([float(r['gbsa']) for r in table] + [float(r['gbsa']) for r in group])
    code = np.asarray([['ACGU'.index(s[p - 1]) for p in POSITIONS] for s in sequences], dtype=np.uint8)
    splits = json.loads((POOLED / 'splits.json').read_text(encoding='utf-8-sig'))
    assert len(y) == 5744

    # 1. label roughness against design-site distance, on random pairs
    generator = np.random.default_rng(2026112306)
    left = generator.integers(0, len(y), 400_000)
    right = generator.integers(0, len(y), 400_000)
    keep = left != right
    left, right = left[keep], right[keep]
    distance = (code[left] != code[right]).sum(axis=1)
    delta = np.abs(y[left] - y[right])
    roughness = {int(d): dict(pairs=int((distance == d).sum()),
                              mean_abs_difference=float(delta[distance == d].mean()))
                 for d in range(13) if (distance == d).sum() >= 200}
    baseline_pair_mean = float(delta.mean())

    # 2./3. densification of the query neighbourhoods and where the gain sits
    group_index = np.arange(3383, 5744, dtype=np.int64)
    strata = []
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        before = nearest(code[test], code[context])
        after = nearest(code[test], code[np.concatenate([context, group_index])])
        improved = after < before
        base = np.load(OUT / 'cells' / f'{seed}_base' / 'prediction.npy')
        plus = np.load(OUT / 'cells' / f'{seed}_plus' / 'prediction.npy')
        strata.append(dict(seed=seed, n_test=int(len(test)), improved=int(improved.sum()),
                           mean_before=float(before.mean()), mean_after=float(after.mean()),
                           delta_spearman=spearman(y[test], plus) - spearman(y[test], base),
                           delta_spearman_improved=(
                               spearman(y[test][improved], plus[improved])
                               - spearman(y[test][improved], base[improved])) if improved.sum() >= 30 else None,
                           delta_spearman_unchanged=(
                               spearman(y[test][~improved], plus[~improved])
                               - spearman(y[test][~improved], base[~improved])) if (~improved).sum() >= 30 else None))
    pooled = dict(
        mean_improved_fraction=float(np.mean([s['improved'] / s['n_test'] for s in strata])),
        mean_distance_before=float(np.mean([s['mean_before'] for s in strata])),
        mean_distance_after=float(np.mean([s['mean_after'] for s in strata])),
        mean_delta_spearman=float(np.mean([s['delta_spearman'] for s in strata])),
        mean_delta_spearman_improved=float(np.mean([s['delta_spearman_improved'] for s in strata
                                                    if s['delta_spearman_improved'] is not None])),
        mean_delta_spearman_unchanged=float(np.mean([s['delta_spearman_unchanged'] for s in strata
                                                     if s['delta_spearman_unchanged'] is not None])),
        improved_row_fraction_of_gain=None)

    # 4. 1-NN reference on the same test rows (nearest design-site neighbour in context)
    one_nn = []
    for split in splits:
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64))
        for arm, rows_used in (('base', context), ('plus', np.concatenate([context, group_index]))):
            distance = (code[test][:, None, :] != code[rows_used][None, :, :]).sum(axis=2)
            closest = rows_used[distance.argmin(axis=1)]
            one_nn.append(dict(seed=int(split['seed']), arm=arm,
                               spearman=spearman(y[test], y[closest])))
    nn = {arm: float(np.mean([r['spearman'] for r in one_nn if r['arm'] == arm]))
          for arm in ('base', 'plus')}

    result = dict(date='2026-11-23', pool_rows=len(y), group5_rows=2361,
                  label_roughness=dict(pairs=int(len(y)) if False else int(len(left)),
                                       random_pair_mean_abs_difference=baseline_pair_mean,
                                       by_site_distance=roughness),
                  densification=pooled,
                  one_nearest_neighbour_spearman=nn,
                  scope='Descriptive mechanism analysis on saved predictions and frozen splits. '
                        'No model was fitted here; the 1-NN numbers are a reference point, not a candidate.',
                  per_split=strata)
    (OUT / 'mechanism.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                        encoding='utf-8')
    print(json.dumps(dict(random_pair_mean_abs_difference=round(baseline_pair_mean, 4),
                          roughness={d: round(v['mean_abs_difference'], 3) for d, v in roughness.items()},
                          densification={k: (round(v, 4) if v is not None else None) for k, v in pooled.items()},
                          one_nn=nn), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
