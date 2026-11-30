"""Data identity, sequence coordinates and experiment records."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TAG = 'rna_vns_ils_1000_20261102'
CFG = ROOT / 'configs/experiments/rna_vns_ils_20261102'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
BASES = 'ACGU'
ARMS = ('G', 'R0', 'D0', 'R1', 'D1')


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def table(path, records, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({name: json.dumps(row.get(name), ensure_ascii=False) if isinstance(row.get(name), (list, dict, tuple)) else row.get(name, '') for name in fields})


def encode(value):
    result = 0
    for base in value:
        result = 4 * result + BASES.index(base)
    return result


def decode(value):
    return ''.join(BASES[(int(value) >> (2 * (11-i))) & 3] for i in range(12))


def sequence(value, reference):
    output = list(reference)
    for position, base in zip(POSITIONS, decode(value)):
        output[position-1] = base
    return ''.join(output)


def key(sequence_value):
    return encode(''.join(sequence_value[i-1] for i in POSITIONS))


def hamming(a, b):
    x = int(a) ^ int(b)
    return ((x | (x >> 1)) & 0x555555).bit_count()


def neighbors(value, radius=1):
    for sites in itertools.combinations(range(12), radius):
        shifts = [2 * (11-i) for i in sites]
        choices = [[b for b in range(4) if b != ((value >> s) & 3)] for s in shifts]
        for bases in itertools.product(*choices):
            child = value
            for s, b in zip(shifts, bases):
                child = (child & ~(3 << s)) | (b << s)
            yield child


def single_support(parent, double):
    changed = [s for s in range(0, 24, 2) if ((parent >> s) & 3) != ((double >> s) & 3)]
    require(len(changed) == 2, 'NOT_A_DOUBLE_MUTANT')
    return tuple((parent & ~(3 << s)) | (double & (3 << s)) for s in changed)


def dataset(root=ROOT):
    active = read(root / 'data/active_dataset.json')
    registered = [r for r in rows(root / 'data/registry.csv') if r['dataset_id'] == active['dataset_id']]
    require(active['dataset_id'] == 'fad_latest_20261021' and len(registered) == 1, 'ACTIVE_DATASET')
    path = root / active['path']
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    require(digest == active['sha256'].upper() == registered[0]['sha256'].upper(), 'REGISTERED_DATA_MISMATCH')
    frame = sorted(rows(path), key=lambda r: r['candidate_id'])
    reference = read(root / 'data/latest_20261021/reference.json')
    require(reference['mutation_positions_1based'] == list(POSITIONS), 'COORDINATES')
    require(len(frame) == 2004 and len({r['Sequence'] for r in frame}) == 2004, 'DATASET_ROWS')
    fixed = [i for i in range(149) if i+1 not in POSITIONS]
    for row in frame:
        s = row['Sequence']
        require(len(s) == 149 and set(s) <= set(BASES), 'SEQUENCE_DOMAIN')
        require(all(s[i] == reference['reference_sequence'][i] for i in fixed), 'SCAFFOLD')
        require(math.isfinite(float(row['gbsa'])), 'NONFINITE_D0_LABEL')
    return frame, reference['reference_sequence'], digest


def original_R(root=ROOT):
    records = rows(root / 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv')
    records = [r for r in records if r['R_external_holdout'] == 'True']
    require(len(records) == 100, 'ORIGINAL_R_COUNT')
    v2 = rows(root / 'reports/one_shot_1000_predict_gain_v2_20261031/main/candidates_1000.csv')
    v2 = [r for r in v2 if r['R_external_holdout'] == 'True']
    require([(r['candidate_id'], r['sequence']) for r in records] == [(r['candidate_id'], r['Sequence']) for r in v2], 'R_IDENTITY')
    return [{'candidate_id': r['candidate_id'], 'sequence': r['sequence'], 'key': key(r['sequence'])} for r in records]
