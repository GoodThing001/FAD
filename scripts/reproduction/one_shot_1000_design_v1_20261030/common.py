"""Paths and exact current-domain representations."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TAG = 'one_shot_1000_design_v1_20261030'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
EVIDENCE = ROOT / 'evidence' / TAG
BASES = 'ACGU'
POSITIONS = (115,116,117,118,119,133,134,135,136,137,138,139)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def plain(value):
    if isinstance(value, dict): return {str(k): plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    return value

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)

def table(path, rows, fields=None):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})

def code(sequence): return ''.join(sequence[p-1] for p in POSITIONS)

def sequence(key, reference):
    result = list(reference)
    for p,b in zip(POSITIONS,key): result[p-1] = b
    return ''.join(result)

def legal(seq, reference):
    return len(seq)==149 and set(seq)<=set(BASES) and all(b==reference[i] for i,b in enumerate(seq) if i+1 not in POSITIONS)

def distance(a,b): return sum(x!=y for x,y in zip(a,b))

def singles(key):
    return sorted(key[:i]+b+key[i+1:] for i in range(12) for b in BASES if b!=key[i])

def doubles(key):
    return sorted(key[:i]+a+key[i+1:j]+b+key[j+1:] for i in range(12) for j in range(i+1,12) for a in BASES for b in BASES if a!=key[i] and b!=key[j])

def features(keys):
    codes = np.array([[BASES.index(b) for b in k] for k in keys], dtype=np.int8)
    return np.eye(4,dtype=np.float32)[codes].reshape(len(keys),48)

def candidate_id(key):
    value = 0
    for b in key: value = value*4 + BASES.index(b)
    return f'OS1000_{value:08d}'
