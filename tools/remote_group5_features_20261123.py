"""Compute the frozen NUPACK M/J features for the group5 return (sharded).

Runs on the server in the NUPACK environment. Splits the input CSV into shards,
runs tools/gbsa_features_nupack.py per shard in parallel subprocesses, then merges
the shard outputs back into the original row order.

Usage:
  /home/hzeng/envs/nupack_env_py39/bin/python -B group5_features_20261123.py <in.csv> <out.npz> [shards]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

TOOL = ROOT / 'tools/gbsa_features_nupack.py'
PYTHON = '/home/hzeng/envs/nupack_env_py39/bin/python'


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    shards = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    work = target.parent / (target.stem + '_shards')
    work.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(source, encoding='utf-8-sig')
    assert 'Sequence' in table.columns and 'candidate_id' in table.columns
    splits = np.array_split(np.arange(len(table)), shards)
    jobs = []
    for index, rows in enumerate(splits):
        part = work / f'in_{index:02d}.csv'
        table.iloc[rows].to_csv(part, index=False)
        out = work / f'out_{index:02d}.npz'
        if out.exists():
            jobs.append((index, out, None))
            continue
        log = open(work / f'log_{index:02d}.txt', 'w')
        process = subprocess.Popen([PYTHON, '-B', str(TOOL), str(part), str(out)],
                                   stdout=log, stderr=subprocess.STDOUT)
        jobs.append((index, out, (process, log)))
    failed = []
    for index, out, handle in jobs:
        if handle is None:
            continue
        process, log = handle
        code = process.wait()
        log.close()
        if code != 0 or not out.exists():
            failed.append(index)
    if failed:
        print(json.dumps(dict(status='FAILED', shards=failed)))
        return 1
    ids, extras, codes = [], [], []
    feature_ids = None
    positions = None
    for index, out, _ in jobs:
        with np.load(out, allow_pickle=False) as saved:
            ids.append(saved['candidate_id'].astype(str))
            extras.append(saved['extra'])
            codes.append(saved['codes'])
            feature_ids = saved['feature_ids'].tolist()
            positions = saved['positions'].tolist()
    ids = np.concatenate(ids)
    extra = np.concatenate(extras)
    code = np.concatenate(codes)
    assert len(ids) == len(table), (len(ids), len(table))
    assert np.array_equal(ids, table['candidate_id'].to_numpy(str))
    assert np.isfinite(extra).all()
    np.savez_compressed(target, candidate_id=ids, codes=code, extra=extra,
                        positions=np.asarray(positions, dtype=np.int64),
                        feature_ids=np.asarray(feature_ids, dtype=str))
    print(json.dumps(dict(status='DONE', rows=int(len(ids)), columns=int(extra.shape[1]),
                          feature_ids=feature_ids, shards=shards, output=str(target))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
