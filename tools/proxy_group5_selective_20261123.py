"""CPU-only diagnostic proxy: can group5 be used selectively?

Same frozen development splits and the same two deliberately simple models as
``proxy_group5_gain_20261123``. Instead of appending all 2361 group5 rows, this
tool appends only the rows whose label-free fragment context already exists in the
training set, which is the mechanism the coverage diagnostic pointed at:

  A_same   group5 rows whose A fragment (115-119) is in the training A set
  B_same   group5 rows whose B fragment (133-139) is in the training B set
  A_or_B   either of the two
  A_and_B  both

Selection uses only sequence fragments of the training rows -- never a label, never
the test set. The 100 confirmation splits and the R100 labels are not touched.
Results are development-stage orientation only, not a P_B or release result.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TAG = 'group5_proxy_selective_20261123'
OUT = ROOT / 'reports' / TAG
INPUTS = {
    'D0': 'data/latest_20261021/dataset.csv',
    'N': 'data/measurement_returns/v2_20261109/nonR/returned_900.csv',
    'G': 'data/measurement_returns/group5_20261123/new_unique_2361.csv',
}
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
TASKS = ('OLD', 'NEW', 'A_GROUP')
SEEDS = {'OLD': range(31109001, 31109031), 'NEW': range(31209001, 31209031),
         'A_GROUP': range(31309001, 31309031)}
ARMS = ('base', 'G_all', 'G_A_same', 'G_B_same', 'G_A_or_B', 'G_A_and_B')
DRAWS = 20000
STAT_SEED = 2026112303
MODEL_SEEDS = {'ridge': 0, 'random_forest': 20261123}


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def table(path, records):
    records = list(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def split(task, seed, sources, groups):
    d, n = [np.flatnonzero(sources == name) for name in ('D0', 'N')]
    held = []
    if task == 'OLD':
        d, te = train_test_split(d, test_size=.2, random_state=seed)
        d.sort()
    elif task == 'NEW':
        n, te = train_test_split(n, test_size=.2, random_state=seed)
        n.sort()
    elif task == 'A_GROUP':
        labels = np.unique(groups[n])
        held = sorted(np.random.default_rng(seed).choice(labels, math.ceil(.2 * len(labels)), replace=False).tolist())
        te = n[np.isin(groups[n], held)]
        d, n = [x[~np.isin(groups[x], held)] for x in (d, n)]
    else:
        raise ValueError(task)
    train = [*d.tolist(), *n.tolist()]
    assert not set(train) & set(te.tolist())
    return dict(task=task, seed=seed, train=train, test=te.tolist())


def spearman(y, p):
    assert np.isfinite(y).all() and np.isfinite(p).all()
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return None
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def make(name, seed):
    if name == 'ridge':
        return Ridge(alpha=1.0)
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)


def paired(values_base, values_other):
    base = np.asarray(values_base, float)
    other = np.asarray(values_other, float)
    delta = other - base
    generator = np.random.default_rng(STAT_SEED)
    index = generator.integers(0, len(delta), (DRAWS, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(n=int(len(delta)), mean_base=float(base.mean()), mean_other=float(other.mean()),
                delta_mean=float(delta.mean()), delta_median=float(np.median(delta)),
                wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()), low=float(low), high=float(high),
                interval='split_randomness_CI')


def main():
    data = {name: rows(ROOT / path) for name, path in INPUTS.items()}
    data['N'].sort(key=lambda r: r['candidate_id'])
    data['G'].sort(key=lambda r: r['candidate_id'])
    order = ['D0', 'N', 'G']
    frame = [dict(record, source=name) for name in order for record in data[name]]
    sequences = [r['Sequence'] for r in frame]
    labels = np.asarray([float(r['gbsa']) for r in frame])
    sources = np.asarray([r['source'] for r in frame])
    assert len(frame) == 5265 and len(set(sequences)) == 5265
    code = np.asarray([['ACGU'.index(s[p - 1]) for p in POSITIONS] for s in sequences], dtype=np.uint8)
    features = np.eye(4, dtype=np.float32)[code].reshape(len(frame), 48)
    a_fragment = np.asarray([s[114:119] for s in sequences])
    b_fragment = np.asarray([s[132:139] for s in sequences])
    groups = a_fragment
    g_index = np.flatnonzero(sources == 'G')

    frozen = read(ROOT / 'configs/experiments/spearman_gain_20261109_r1/shared_splits.json')
    frozen = {task: {int(spec['seed']): spec for spec in frozen['development'][task]} for task in TASKS}

    records = []
    for task in TASKS:
        for seed in SEEDS[task]:
            spec = split(task, seed, sources, groups)
            saved = frozen[task][seed]
            assert [frame[i]['candidate_id'] for i in spec['train']] == \
                   [frame[i]['candidate_id'] for i in saved['D0'] + saved['N']], (task, seed)
            base = np.asarray(spec['train'])
            test = np.asarray(spec['test'])
            train_a = set(a_fragment[base])
            train_b = set(b_fragment[base])
            a_same = np.asarray([groups[i] in train_a for i in g_index])
            b_same = np.asarray([b_fragment[i] in train_b for i in g_index])
            selection = {
                'G_all': np.ones(len(g_index), bool),
                'G_A_same': a_same,
                'G_B_same': b_same,
                'G_A_or_B': a_same | b_same,
                'G_A_and_B': a_same & b_same,
            }
            arm_index = {'base': base}
            for name, mask in selection.items():
                arm_index[name] = np.asarray([*base.tolist(), *g_index[mask].tolist()])
            assert all(len(v) > len(base) for k, v in arm_index.items() if k != 'base'), 'empty arm'
            for model in ('ridge', 'random_forest'):
                scores = {}
                for arm in ARMS:
                    estimator = make(model, MODEL_SEEDS[model])
                    estimator.fit(features[arm_index[arm]], labels[arm_index[arm]])
                    scores[arm] = spearman(labels[test], estimator.predict(features[test]))
                record = dict(task=task, seed=seed, model=model, n_base=len(base), n_test=len(test))
                for name, mask in selection.items():
                    record['n_' + name] = int(mask.sum())
                for arm in ARMS:
                    assert scores[arm] is not None
                    record['spearman_' + arm] = scores[arm]
                records.append(record)
    table(OUT / 'selective_metrics.csv', records)

    summary = {}
    for model in ('ridge', 'random_forest'):
        summary[model] = {}
        for task in TASKS:
            subset = [r for r in records if r['model'] == model and r['task'] == task]
            summary[model][task] = {
                'arm_sizes': {name: dict(mean=float(np.mean([r['n_' + name] for r in subset])),
                                         min=int(min(r['n_' + name] for r in subset)),
                                         max=int(max(r['n_' + name] for r in subset)))
                              for name in ARMS[1:]},
                'spearman': {arm: dict(mean=float(np.mean([r['spearman_' + arm] for r in subset])),
                                       median=float(np.median([r['spearman_' + arm] for r in subset])))
                             for arm in ARMS},
                'paired': {arm: paired([r['spearman_base'] for r in subset],
                                       [r['spearman_' + arm] for r in subset]) for arm in ARMS[1:]}}
    write(OUT / 'summary.json', dict(
        tag=TAG, date='2026-11-23', status='DIAGNOSTIC_PROXY_NOT_P_B',
        models={'ridge': 'Ridge(alpha=1.0) on the 48 column P12 one-hot encoding',
                'random_forest': 'RandomForestRegressor(n_estimators=200, min_samples_leaf=5) on the same 48 columns'},
        arms={arm: 'D0 fold train + N 900' if arm == 'base' else
              'D0 fold train + N 900 + selected group5 rows (' + arm + ')' for arm in ARMS},
        selection='Fragment membership of the current training rows only; no label, no test row and '
                  'no R100 information is used to choose rows.',
        splits=dict(stage='development only', tasks=TASKS,
                    seeds={task: [min(SEEDS[task]), max(SEEDS[task])] for task in TASKS},
                    frozen_registry_check='exact candidate_id identity on train and test'),
        summary=summary,
        scope='Development-stage orientation with deliberately simple CPU models. Not P_B, not a release '
              'result; the 100 confirmation splits and the R100 labels were not used.',
        model_calls_added=0, R_labels_read=False, confirmation_splits_used=0))
    for model in ('ridge', 'random_forest'):
        for task in TASKS:
            block = summary[model][task]
            for arm in ARMS[1:]:
                item = block['paired'][arm]
                print('%-14s %-8s %-9s n_sel %4.0f base %.4f other %.4f delta %+.4f [%+.4f,%+.4f] %d/%d/%d' % (
                    model, task, arm, block['arm_sizes'][arm]['mean'], item['mean_base'], item['mean_other'],
                    item['delta_mean'], item['low'], item['high'], item['wins'], item['ties'], item['losses']))


if __name__ == '__main__':
    main()
