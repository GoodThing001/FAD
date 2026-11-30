"""CPU-only diagnostic proxy: does adding group5 help a cheap frozen model?

This is NOT the P_B candidate. It fits two deliberately simple, CPU-only models
inside the frozen development splits of ``spearman_gain_20261109_r1`` and reports
three paired contrasts:

* control ``D0`` -> ``D0+N``  (the known small OLD gain, used to calibrate the proxy)
* treatment ``D0+N`` -> ``D0+N+G`` (the group5 question)

The 100 confirmation splits are not touched, the R100 labels are not read, and no
TabPFN/TabICL weight is loaded. Results are development-stage orientation only and
must not be quoted as a P_B or release result.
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
TAG = 'group5_proxy_gain_20261123'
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
MODEL_SEEDS = {'ridge': 0, 'random_forest': 20261123}
DRAWS = 20000
STAT_SEED = 2026112302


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
    return dict(task=task, seed=seed, train=train, test=te.tolist(), test_A=held)


def spearman(y, p):
    assert np.isfinite(y).all() and np.isfinite(p).all()
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return None
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def make(name, seed):
    if name == 'ridge':
        return Ridge(alpha=1.0)
    if name == 'random_forest':
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    raise ValueError(name)


def paired(values_base, values_plus):
    base = np.asarray(values_base, float)
    plus = np.asarray(values_plus, float)
    delta = plus - base
    generator = np.random.default_rng(STAT_SEED)
    index = generator.integers(0, len(delta), (DRAWS, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(n=int(len(delta)), mean_base=float(base.mean()), mean_plus=float(plus.mean()),
                delta_mean=float(delta.mean()), delta_median=float(np.median(delta)),
                wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()), low=float(low), high=float(high),
                interval='split_randomness_CI')


def describe(values):
    values = np.asarray(values, float)
    return dict(n=int(values.size), mean=float(values.mean()), median=float(np.median(values)),
                std=float(values.std(ddof=1)))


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
    groups = np.asarray([s[114:119] for s in sequences])
    g_index = np.flatnonzero(sources == 'G')

    frozen = read(ROOT / 'configs/experiments/spearman_gain_20261109_r1/shared_splits.json')
    frozen = {stage: {task: {int(spec['seed']): spec for spec in frozen[stage][task]} for task in TASKS}
              for stage in ('development',)}
    records = []
    strata = []
    for task in TASKS:
        for seed in SEEDS[task]:
            spec = split(task, seed, sources, groups)
            saved = frozen['development'][task][seed]
            assert [frame[i]['candidate_id'] for i in spec['train']] == \
                   [frame[i]['candidate_id'] for i in saved['D0'] + saved['N']], (task, seed)
            assert [frame[i]['candidate_id'] for i in spec['test']] == \
                   [frame[i]['candidate_id'] for i in saved['test']], (task, seed)
            d0_only = np.asarray(saved['D0'])
            base = np.asarray(spec['train'])
            plus = np.asarray([*spec['train'], *g_index.tolist()])
            test = np.asarray(spec['test'])
            for model in ('ridge', 'random_forest'):
                scores = {}
                prediction = {}
                for arm, train in (('D0', d0_only), ('base', base), ('plus', plus)):
                    estimator = make(model, MODEL_SEEDS[model])
                    estimator.fit(features[train], labels[train])
                    prediction[arm] = estimator.predict(features[test])
                    scores[arm] = spearman(labels[test], prediction[arm])
                assert all(v is not None for v in scores.values())
                records.append(dict(task=task, seed=seed, model=model,
                                    n_train_D0=len(d0_only), n_train_base=len(base),
                                    n_train_plus=len(plus), n_test=len(test),
                                    spearman_D0=scores['D0'], spearman_base=scores['base'],
                                    spearman_plus=scores['plus'],
                                    delta_N=scores['base'] - scores['D0'],
                                    delta_G=scores['plus'] - scores['base']))
                in_g = np.asarray([groups[i] in set(groups[g_index]) for i in test])
                for label, mask in (('A_family_in_group5', in_g), ('A_family_not_in_group5', ~in_g)):
                    if mask.sum() < 20:
                        continue
                    left = spearman(labels[test][mask], prediction['base'][mask])
                    right = spearman(labels[test][mask], prediction['plus'][mask])
                    if left is None or right is None:
                        continue
                    strata.append(dict(task=task, seed=seed, model=model, stratum=label,
                                       n=int(mask.sum()), spearman_base=left, spearman_plus=right,
                                       delta=right - left))
    table(OUT / 'proxy_metrics.csv', records)
    table(OUT / 'proxy_strata.csv', strata)

    summary = {}
    for model in ('ridge', 'random_forest'):
        summary[model] = {}
        for task in TASKS:
            subset = [r for r in records if r['model'] == model and r['task'] == task]
            summary[model][task] = dict(
                control_N=paired([r['spearman_D0'] for r in subset], [r['spearman_base'] for r in subset]),
                treatment_G=paired([r['spearman_base'] for r in subset], [r['spearman_plus'] for r in subset]))
            summary[model][task]['spearman_D0'] = describe([r['spearman_D0'] for r in subset])
            summary[model][task]['spearman_base'] = describe([r['spearman_base'] for r in subset])
            summary[model][task]['spearman_plus'] = describe([r['spearman_plus'] for r in subset])
        summary[model]['strata'] = {}
        for task in TASKS:
            for label in ('A_family_in_group5', 'A_family_not_in_group5'):
                subset = [r for r in strata if r['model'] == model and r['task'] == task and r['stratum'] == label]
                if subset:
                    summary[model]['strata'][task + '_' + label] = paired(
                        [r['spearman_base'] for r in subset], [r['spearman_plus'] for r in subset])
    write(OUT / 'summary.json', dict(
        tag=TAG, date='2026-11-23', status='DIAGNOSTIC_PROXY_NOT_P_B',
        models={'ridge': 'Ridge(alpha=1.0) on the 48 column P12 one-hot encoding',
                'random_forest': 'RandomForestRegressor(n_estimators=200, min_samples_leaf=5) on the same 48 columns'},
        arms=dict(D0='D0 fold train only', base='D0 fold train + N 900',
                  plus='D0 fold train + N 900 + G 2361'),
        contrasts=dict(control_N='base - D0 (calibration on the known small OLD gain)',
                       treatment_G='plus - base (group5 question)'),
        splits=dict(stage='development only', tasks=TASKS,
                    seeds={task: [min(SEEDS[task]), max(SEEDS[task])] for task in TASKS},
                    frozen_registry_check='exact candidate_id identity on train and test'),
        summary=summary,
        scope='Development-stage orientation with a deliberately simple CPU model. '
              'Neither model is P_B, neither is the release reference, and the 100 confirmation '
              'splits and the R100 labels were not used. Do not quote these numbers as a P_B result.',
        model_calls_added=0, R_labels_read=False, confirmation_splits_used=0))
    for model in ('ridge', 'random_forest'):
        for task in TASKS:
            row = summary[model][task]
            for kind in ('control_N', 'treatment_G'):
                item = row[kind]
                print('%-14s %-8s %-11s base %.4f plus %.4f delta %+.4f [%+.4f,%+.4f] %d/%d/%d' % (
                    model, task, kind, item['mean_base'], item['mean_plus'], item['delta_mean'],
                    item['low'], item['high'], item['wins'], item['ties'], item['losses']))


if __name__ == '__main__':
    main()
