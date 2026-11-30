"""Richer NUPACK observables for every row of the fixed pool (sharded).

For each 149 nt sequence, with NUPACK 4.0.0.27 at RNA/30C:
  mfe                 minimum free energy of the ensemble
  defect              ensemble defect against the frozen reference structure
  unpaired            unpaired probability at each of the 12 design sites
  mean_unpaired_A/B   mean unpaired probability over the A (115-119) and B (133-139) tracts
  pair_mass           total base-pair probability mass
  mean_distance       mean pairing partner distance
  p_open_67           unpaired probability at position 68 (loop anchor)

Usage: python rich_features_20261123.py in.csv out.npz [shards]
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

POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
A_SITES = (115, 116, 117, 118, 119)
B_SITES = (133, 134, 135, 136, 137, 138, 139)
REFERENCE_FILE = ROOT / 'data/latest_20261021/reference.json'


def one(sequence, model, reference_structure):
    import nupack
    matrix = nupack.pairs(strands=[sequence], model=model).to_array()
    mfe = nupack.mfe(strands=[sequence], model=model)
    energy = float(mfe[0].energy)
    try:
        defect = float(nupack.defect(strands=[sequence], structure=reference_structure, model=model))
    except Exception:
        defect = float(len(sequence))
    unpaired = [float(matrix[p - 1, p - 1]) for p in POSITIONS]
    distances = np.abs(np.arange(len(sequence))[:, None] - np.arange(len(sequence))[None, :])
    pair_mass = float(matrix.sum() / 2.0)
    upper = np.triu(matrix, 1)
    mean_distance = float((upper * distances).sum() / max(upper.sum(), 1e-12)) if upper.sum() > 0 else 0.0
    values = [energy, defect] + unpaired + [
        float(np.mean([matrix[p - 1, p - 1] for p in A_SITES])),
        float(np.mean([matrix[p - 1, p - 1] for p in B_SITES])),
        pair_mass, mean_distance, float(matrix[67, 67])]
    return values


NAMES = (['mfe', 'defect'] + [f'unpaired_{p}' for p in POSITIONS] +
         ['mean_unpaired_A', 'mean_unpaired_B', 'pair_mass', 'mean_distance', 'p_open_68'])


def worker(argv):
    import nupack
    source, target = Path(argv[0]), Path(argv[1])
    table = pd.read_csv(source, encoding='utf-8-sig')
    model = nupack.Model(material='rna', celsius=30)
    reference = json.loads(REFERENCE_FILE.read_text(encoding='utf-8'))['reference_sequence']
    reference_structure = str(nupack.mfe(strands=[reference], model=model)[0].structure)
    extra = np.zeros((len(table), len(NAMES)), dtype=np.float64)
    for index, sequence in enumerate(table['Sequence'].astype(str).tolist()):
        extra[index] = one(sequence, model, reference_structure)
    np.savez_compressed(target, candidate_id=np.asarray(table['candidate_id'].tolist(), dtype=str),
                        extra=extra, names=np.asarray(NAMES, dtype=str))
    print(json.dumps(dict(rows=int(len(extra)))))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(sys.argv[2:])
        return 0
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    shards = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    work = target.parent / (target.stem + '_shards')
    work.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(source, encoding='utf-8-sig')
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
        process = subprocess.Popen([sys.executable, '-B', __file__, '--worker', str(part), str(out)],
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
    ids, matrices = [], []
    for index, out, _ in jobs:
        with np.load(out, allow_pickle=False) as saved:
            ids.append(saved['candidate_id'].astype(str))
            matrices.append(saved['extra'])
    ids = np.concatenate(ids)
    extra = np.concatenate(matrices)
    assert np.array_equal(ids, np.asarray(table['candidate_id'].tolist(), dtype=str))
    assert np.isfinite(extra).all()
    np.savez_compressed(target, candidate_id=ids, extra=extra, names=np.asarray(NAMES, dtype=str))
    print(json.dumps(dict(status='DONE', rows=int(len(ids)), columns=int(extra.shape[1]),
                          names=NAMES, shards=shards)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
