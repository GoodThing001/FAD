"""Synthetic-only inputs and serial accounting for native adaptation."""
from pathlib import Path
import json, time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TAG = 'rna_feature_adaptation_round16_20261027'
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
    path=CFG/'limits_dual2_active.json'
    return read(path if path.exists() else CFG/'limits.json')


def event(kind, **values):
    with (OUT / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'time_unix': time.time(), 'kind': kind, **values}, allow_nan=False) + '\n')


def reserve(key, count=1):
    d = read(OUT / 'call_ledger.json'); p = plan()
    if time.time() >= p['task_deadline_unix']:
        raise TimeoutError('technical_stage_wall_cap')
    if d['GPU_stage_wall_seconds'] >= p['GPU_stage_wall_seconds']:
        raise TimeoutError('technical_GPU_cap')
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
    np.savez(folder / 'synthetic.npz', codes=codes, X=x, y=y, D=d, F=f, V=v, Q=q,
             changed_query=changed)
    write(folder / 'rules.json', {'generators': s, 'D_rows': len(d), 'F_rows': len(f), 'V_rows': len(v),
          'Q_rows': len(q), 'source': 'independent synthetic arrays; no real dataset labels or partitions'})
    groups = (codes[:, :5] * (4 ** np.arange(5))).sum(axis=1)
    gf, gv = next(GroupShuffleSplit(n_splits=1, test_size=.1,
        random_state=p['seed_mapping']['group_check']['derived_uint32']).split(d, groups=groups[d]))
    assert not set(groups[d[gf]]) & set(groups[d[gv]])
    assert not set(q) & (set(f) | set(v)) and set(f) | set(v) == set(d)
    assert np.all(x.reshape(-1, 12, 4).sum(axis=2) == 1)
    np.savez(folder / 'group_indices.npz', group_F=d[gf], group_V=d[gv], groups=groups)


def check_seed_contract():
    from sklearn.utils import check_random_state
    from .worker import estimator_kwargs
    p=plan();s=p['synthetic'];z=inputs();mapping=p['seed_mapping']
    expected_codes=np.random.default_rng(202610271601).integers(0,4,(2004,12))
    expected_y=np.random.default_rng(202610271602).standard_normal(2004)
    permutation=np.random.default_rng(202610271603).permutation(np.arange(1603))
    assert np.array_equal(z['codes'],expected_codes)
    assert np.array_equal(z['X'],np.eye(4,dtype=np.float32)[expected_codes].reshape(2004,48))
    assert np.array_equal(z['y'],expected_y)
    assert np.array_equal(z['V'],np.sort(permutation[:161])) and np.array_equal(z['F'],np.sort(permutation[161:]))
    assert set(z['F'])|set(z['V'])==set(z['D']) and not set(z['F'])&set(z['V'])
    assert not set(z['D'])&set(z['Q'])
    for item in mapping.values():
        derived=int(np.random.SeedSequence(item['logical_seed']).generate_state(1,dtype=np.uint32)[0])
        assert item['derived_uint32']==derived and 0<=derived<=np.iinfo(np.uint32).max
        check_random_state(derived)
    training=mapping['training_deployment']['derived_uint32']
    assert p['native_kwargs']['random_state']==training
    for arm in ['fit1','fit2','T','zero']:
        assert estimator_kwargs(OUT/arm/'best.ckpt')['random_state']==training
    source=(ROOT/'scripts/reproduction'/TAG/'worker.py').read_text(encoding='utf-8')
    assert "seed = p['seed_mapping']['training_deployment']['derived_uint32'];" in source
    group=np.load(OUT/'inputs/group_indices.npz')
    assert not set(group['groups'][group['group_F']])&set(group['groups'][group['group_V']])
    assert set(group['group_F'])|set(group['group_V'])==set(z['D'])
    write(OUT/'seed_contract_checks.json',{'status':'PASS_SEED_BOUNDARY_NO_MODEL_CALLS',
        'default_rng_sequences_labels_and_FV_unchanged':True,'uint32_seed_mapping':mapping,
        'all_legacy_interfaces_receive_derived_values':True,'F_V_Q_isolation':True,
        'synthetic_group_partition_disjoint':True,'shared_training_and_deployment_seed':training,
        'model_loads':0,'model_calls':0})

