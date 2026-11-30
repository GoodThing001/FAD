"""Synthetic-only inputs and serial accounting for native adaptation."""
from pathlib import Path
import json, time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TAG = 'tabicl_finetune_round15_feasibility_20261026'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def plan():
    return read(CFG / 'limits.json')


def event(kind, **values):
    with (OUT / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'time_unix': time.time(), 'kind': kind, **values}, allow_nan=False) + '\n')


def reserve(key, count=1):
    d = read(OUT / 'call_ledger.json'); p = plan()
    if time.time() >= p['task_deadline_unix']:
        raise TimeoutError('whole_task_60_minutes')
    if d['GPU_stage_wall_seconds'] >= 1800:
        raise TimeoutError('GPU_stage_30_minutes')
    if d['attempts'][key] + count > p['caps'][key]:
        raise RuntimeError('call_cap_' + key)
    d['attempts'][key] += count; write(OUT / 'call_ledger.json', d)


def complete(key, count=1):
    d = read(OUT / 'call_ledger.json'); d['completed'][key] += count
    write(OUT / 'call_ledger.json', d)


def inputs():
    return np.load(OUT / 'inputs' / 'synthetic.npz')


def prepare():
    from sklearn.model_selection import GroupShuffleSplit
    p = plan(); s = p['synthetic']; folder = OUT / 'inputs'; folder.mkdir()
    codes = np.random.default_rng(s['sequence_seed']).integers(0, 4, (2004, 12))
    x = np.eye(4, dtype=np.float32)[codes].reshape(2004, 48)
    y = np.random.default_rng(s['target_seed']).standard_normal(2004)
    d = np.arange(1603); q = np.arange(1603, 2004)
    permutation = np.random.default_rng(s['split_seed']).permutation(d)
    v = np.sort(permutation[:161]); f = np.sort(permutation[161:])
    altered = codes[q].copy(); altered[:, 0] = (altered[:, 0] + 1) % 4
    changed = np.eye(4, dtype=np.float32)[altered].reshape(401, 48)
    groups = (codes[:, :5] * (4 ** np.arange(5))).sum(axis=1)
    gf, gv = next(GroupShuffleSplit(n_splits=1, test_size=.1, random_state=s['split_seed']).split(d, groups=groups[d]))
    assert not set(groups[d[gf]]) & set(groups[d[gv]])
    assert not set(q) & (set(f) | set(v)) and set(f) | set(v) == set(d)
    assert np.all(x.reshape(-1, 12, 4).sum(axis=2) == 1)
    np.savez(folder / 'synthetic.npz', codes=codes, X=x, y=y, D=d, F=f, V=v, Q=q,
             changed_query=changed, group_F=d[gf], group_V=d[gv])
    write(folder / 'rules.json', {'generators': s, 'D_rows': len(d), 'F_rows': len(f), 'V_rows': len(v),
          'Q_rows': len(q), 'training_groups_disjoint_validation_groups': True,
          'source': 'independent synthetic arrays; no real dataset labels or partitions'})

