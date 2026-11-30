"""Independent replay records, data identity and finite call accounting."""
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TAG = 'batch_information_gain_20261103'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
POSITIONS = [115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def table(path, records):
    records = list(records)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def number(text):
    value = 0
    for base in text:
        value = value*4+'ACGU'.index(base)
    return value


def code_array(values):
    return ((np.asarray(values, dtype=np.uint32)[:, None] >> np.arange(22, -1, -2, dtype=np.uint32)) & 3).astype(np.uint8)


def features(array):
    return np.eye(4, dtype=np.float32)[array].reshape(-1, 48)


def derived(seed, stream):
    return int(np.random.SeedSequence([20261104, seed, stream]).generate_state(1)[0])


def gpu_limit(total_gib, free_gib):
    import math
    cap = math.floor(min(.8*total_gib, free_gib-2)*4)/4
    assert cap >= 2, 'INSUFFICIENT_GPU_HEADROOM'
    return cap


def data():
    active = read(ROOT / 'data/active_dataset.json')
    registered = next(r for r in rows(ROOT / 'data/registry.csv') if r['dataset_id'] == active['dataset_id'])
    assert active['dataset_id'] == 'fad_latest_20261021'
    digest = hashlib.sha256((ROOT / active['path']).read_bytes()).hexdigest().upper()
    assert digest == active['sha256'].upper() == registered['sha256'].upper()
    frame = sorted(rows(ROOT / active['path']), key=lambda r: r['candidate_id'])
    reference = read(ROOT / 'data/latest_20261021/reference.json')['reference_sequence']
    assert len(frame) == len({r['Sequence'] for r in frame}) == 2004
    assert all(len(r['Sequence']) == 149 and all(r['Sequence'][j] == reference[j] for j in range(149) if j+1 not in POSITIONS) for r in frame)
    keys = np.array([number(''.join(r['Sequence'][p-1] for p in POSITIONS)) for r in frame], dtype=np.uint32)
    y = np.array([float(r['gbsa']) for r in frame])
    assert np.isfinite(y).all()
    return frame, keys, y, digest


def validate_split(spec, total=2004):
    L, U, H = [set(spec[k]) for k in ['L', 'U', 'H']]
    assert len(L) == len(spec['L']) == 400 and len(U) == len(spec['U']) >= 900
    assert len(H) == len(spec['H']) > 1 and not (L & U or L & H or U & H)
    assert L | U | H == set(range(total))


class Ledger:
    def __init__(self):
        self.plan = read(CFG / 'frozen_plan.json')
        self.path = OUT / 'call_ledger.json'
        assert not self.path.exists(), 'NO_AUTOMATIC_RETRY'
        self.started = time.time()
        self.values = {k: 0 for k in ['model_loads_attempted', 'model_loads_completed', 'contexts_attempted', 'contexts_completed', 'predicts_attempted', 'predicts_returned', 'predicts_completed', 'views_charged', 'views_completed']}
        write(self.path, self.values)

    def charge(self, key, n=1):
        self.tick()
        assert self.values[key]+n <= self.plan['limits'].get(key, float('inf')), 'CALL_BUDGET_'+key
        self.values[key] += n
        write(self.path, self.values)

    def tick(self):
        assert time.time()-self.started <= self.plan['model_process_wall_seconds'], 'MODEL_PROCESS_DEADLINE'
        assert time.time()-self.plan['created_unix'] <= self.plan['numeric_cutoff_seconds'], 'AUDIT_DELIVERY_RESERVE'
