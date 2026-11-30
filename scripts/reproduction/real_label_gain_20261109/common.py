"""Data contracts and finite accounting for the fixed three-arm comparison."""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TAG = 'real_label_gain_20261109'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
SEED = 20261030
COUNTERS = ('model_loads_attempted', 'model_loads_completed', 'contexts_attempted',
            'contexts_completed', 'predicts_attempted', 'predicts_returned',
            'predicts_completed', 'views_charged', 'views_completed')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, records):
    records = list(records)
    assert records
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def codes(records):
    return np.asarray([['ACGU'.index(r['Sequence'][p - 1]) for p in POSITIONS]
                       for r in records], dtype=np.uint8)


def code_text(record):
    return ''.join(record['Sequence'][p - 1] for p in POSITIONS)


def features(array):
    array = np.asarray(array)
    assert array.ndim == 2 and array.shape[1] == 12 and np.all((array >= 0) & (array < 4))
    return np.eye(4, dtype=np.float32)[array].reshape(-1, 48)


def gpu_limit(total_gib, free_gib):
    cap = math.floor(min(0.8 * total_gib, free_gib - 2) * 4) / 4
    assert cap >= 2, 'INSUFFICIENT_GPU_HEADROOM'
    return cap


def validate_groups(groups, reference):
    seen_ids, seen_sequences = set(), set()
    for name, expected in [('D0', 2004), ('N', 900), ('S', 379), ('R', 100)]:
        records = groups[name]
        assert len(records) == expected, 'GROUP_ROW_COUNT_' + name
        for record in records:
            candidate_id, sequence = record['candidate_id'], record['Sequence']
            assert candidate_id and candidate_id not in seen_ids, 'DUPLICATE_CANDIDATE_ID'
            assert sequence not in seen_sequences, 'DUPLICATE_SEQUENCE'
            assert len(sequence) == 149 and set(sequence) <= set('ACGU'), 'INVALID_SEQUENCE'
            assert all(sequence[j] == reference[j] for j in range(149) if j + 1 not in POSITIONS), 'SCAFFOLD_MISMATCH'
            seen_ids.add(candidate_id)
            seen_sequences.add(sequence)
            if name == 'R':
                assert set(record) == {'candidate_id', 'Sequence', 'code'}, 'R_FILE_MUST_BE_IDENTITY_ONLY'
                assert record['code'] == code_text(record), 'R_CODE_MISMATCH'
            else:
                assert set(record) == {'candidate_id', 'Sequence', 'gbsa', 'dock', 'length'}, 'TRAIN_FIELDS'
                assert int(record['length']) == 149 and math.isfinite(float(record['gbsa'])), 'INVALID_TRAIN_LABEL'


def load_groups():
    plan = read(CFG / 'frozen_plan.json')
    groups = {name: rows(ROOT / path) for name, path in plan['inputs'].items()}
    reference = read(ROOT / 'data/latest_20261021/reference.json')['reference_sequence']
    validate_groups(groups, reference)
    return groups


def validate_split(spec, nonr_ids):
    train, val = spec['train_ids'], spec['val_ids']
    assert len(train) == len(set(train)) == 720, 'SPLIT_TRAIN_COUNT'
    assert len(val) == len(set(val)) == 180, 'SPLIT_VALIDATION_COUNT'
    assert not set(train).intersection(val), 'SPLIT_OVERLAP'
    assert set(train).union(val) == set(nonr_ids), 'SPLIT_IDENTITY'


def arm_training(groups, train_ids=None):
    selected = groups['N'] if train_ids is None else [r for r in groups['N'] if r['candidate_id'] in set(train_ids)]
    result = {'A': groups['D0'], 'B': groups['D0'] + selected,
              'C': groups['D0'] + selected + groups['S']}
    return {name: sorted(records, key=lambda r: r['candidate_id']) for name, records in result.items()}


class Ledger:
    def __init__(self, plan=None, path=None):
        self.plan = read(CFG / 'frozen_plan.json') if plan is None else plan
        self.path = OUT / 'call_ledger.json' if path is None else Path(path)
        assert not self.path.exists(), 'NO_AUTOMATIC_RETRY'
        self.started = time.time()
        self.values = {name: 0 for name in COUNTERS}
        write(self.path, self.values)

    def charge(self, key, n=1):
        self.tick()
        assert key in self.values and isinstance(n, int) and n > 0
        assert self.values[key] + n <= self.plan['limits'].get(key, float('inf')), 'CALL_BUDGET_' + key
        self.values[key] += n
        write(self.path, self.values)

    def tick(self):
        assert time.time() - self.started <= self.plan['model_process_wall_seconds'], 'MODEL_PROCESS_DEADLINE'
        assert time.time() - self.plan['created_unix'] <= self.plan['numeric_cutoff_seconds'], 'AUDIT_DELIVERY_RESERVE'
