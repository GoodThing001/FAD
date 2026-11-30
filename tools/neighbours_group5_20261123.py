"""Exact design-site neighbour accounting for the group5 batch.

Counts how many new local constraints the 2361 group5 rows actually add to the
3383 row pool: exact numbers of sequence pairs at Hamming distance 1, 2 and 3 on
the 12 design sites, split into within-prior, within-group5 and cross-batch, plus
the nearest-prior distance distribution of every group5 row.
"""
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/group5_added_model_20261123'
POOLED = Path('D:/Codex_Workspaces/worktrees/ef56/FAD_clean/reports/spearman055_20261110/pooled3383_20261113')
G5 = ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def pairs_at(code, k):
    """All index pairs whose design-site Hamming distance is exactly k."""
    buckets = defaultdict(list)
    for subset in itertools.combinations(range(12), 12 - k):
        buckets.clear()
        for index, row in enumerate(code):
            buckets[bytes(row[list(subset)] + 1)].append(index)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for a, b in itertools.combinations(members, 2):
                if int((code[a] != code[b]).sum()) == k:
                    yield a, b


def main():
    prior = rows(POOLED / 'dataset.csv')
    group = rows(G5)
    group.sort(key=lambda r: r['candidate_id'])
    sequences = [r['Sequence'] for r in prior] + [r['Sequence'] for r in group]
    y = np.asarray([float(r['gbsa']) for r in prior] + [float(r['gbsa']) for r in group])
    code = np.asarray([['ACGU'.index(s[p - 1]) for p in POSITIONS] for s in sequences], dtype=np.uint8)
    is_group = np.arange(len(y)) >= 3383

    result = dict(date='2026-11-23', prior_rows=3383, group5_rows=2361, pool_rows=5744, distances={})
    for k in (1, 2, 3):
        counter = Counter()
        deltas = []
        for a, b in pairs_at(code, k):
            kind = ('group5' if is_group[a] else 'prior') + '-' + ('group5' if is_group[b] else 'prior')
            counter[kind] += 1
            deltas.append(abs(y[a] - y[b]))
        result['distances'][k] = dict(pairs=dict(counter),
                                      n=int(len(deltas)),
                                      mean_abs_label_difference=float(np.mean(deltas)) if deltas else None,
                                      median_abs_label_difference=float(np.median(deltas)) if deltas else None)

    # nearest prior distance for every group5 row, and how many prior rows see a
    # group5 row at distance 1 or 2 (the rows whose neighbourhood actually changed)
    prior_code, group_code = code[:3383], code[3383:]
    nearest = np.full(3383, 99, dtype=np.int16)
    chunk = max(1, 4_000_000 // 2361)
    for start in range(0, 3383, chunk):
        piece = prior_code[start:start + chunk]
        distance = (piece[:, None, :] != group_code[None, :, :]).sum(axis=2)
        nearest[start:start + chunk] = distance.min(axis=1)
    group_nearest = np.empty(2361, dtype=np.int16)
    for start in range(0, 2361, 512):
        piece = group_code[start:start + 512]
        group_nearest[start:start + 512] = (piece[:, None, :] != prior_code[None, :, :]).sum(axis=2).min(axis=1)
    result['nearest_prior'] = dict(
        group5_rows_nearest_histogram={str(k): int((group_nearest == k).sum()) for k in range(1, 13)},
        prior_rows_with_group5_neighbour_within_1=int((nearest <= 1).sum()),
        prior_rows_with_group5_neighbour_within_2=int((nearest <= 2).sum()),
        prior_rows_with_group5_neighbour_within_3=int((nearest <= 3).sum()))
    result['scope'] = ('Exact combinatorial counts on the 12 design sites. Distance 1 means one single '
                       'nucleotide substitution apart; the 137 invariant positions are identical in every row.')
    (OUT / 'neighbour_accounting.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result['distances'], ensure_ascii=False, indent=1))
    print(json.dumps(result['nearest_prior'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
