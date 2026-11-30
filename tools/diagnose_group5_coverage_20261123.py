"""Zero-model-call expected-effect diagnostic for adding group5 to D0+N.

Reuses the frozen split generators of ``spearman_gain_20261109_r1`` (exact
regeneration is asserted against ``configs/experiments/spearman_gain_20261109_r1/
shared_splits.json``) and measures, for every OLD/NEW/A_GROUP split, how the
training set would change if group5 (2361 rows) were appended:

* A (115-119) and B (133-139) fragment coverage of the test rows;
* nearest site-Hamming distance from each test row to its training set;
* fragment/structure overlap between group5 and the existing D0/N rows.

No fitted model is loaded, no prediction is made, no R100 label is read.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TAG = 'group5_addition_20261123'
OUT = ROOT / 'reports' / TAG
REGISTRY = ROOT / 'configs/experiments/spearman_gain_20261109_r1/shared_splits.json'
INPUTS = {
    'D0': 'data/latest_20261021/dataset.csv',
    'N': 'data/measurement_returns/v2_20261109/nonR/returned_900.csv',
    'G': 'data/measurement_returns/group5_20261123/new_unique_2361.csv',
}
S_FILE = 'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
TASKS = ('OLD', 'NEW', 'A_GROUP')
RANGES = {'development': [31109001, 31209001, 31309001], 'confirmation': [32109001, 32209001, 32309001]}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, records):
    records = list(records)
    assert records
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def split(task, seed, sources, groups):
    """Frozen split rule of spearman_gain_20261109_r1.protocol.split (inner folds omitted)."""
    d, n, s = [np.flatnonzero(sources == name) for name in ('D0', 'N', 'S')]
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
        d, n, s = [x[~np.isin(groups[x], held)] for x in (d, n, s)]
    else:
        raise ValueError(task)
    tr = [*d.tolist(), *n.tolist(), *s.tolist()]
    assert not set(tr) & set(te.tolist())
    assert len(set(tr)) == len(tr)
    return dict(task=task, seed=seed, train=tr, test=te.tolist(), test_A=held)


def nearest(array, reference):
    """Minimum site-Hamming distance from every row of ``array`` to ``reference``."""
    assert reference.shape[0] > 0
    # exact: compare against every reference row in blocks (12 uint8 columns)
    chunk = max(1, 2_000_000 // max(1, reference.shape[0]))
    out = np.empty(array.shape[0], dtype=np.int16)
    for start in range(0, array.shape[0], chunk):
        block = array[start:start + chunk]
        distance = (block[:, None, :] != reference[None, :, :]).sum(axis=2)
        out[start:start + chunk] = distance.min(axis=1)
    return out


def fragments(sequences):
    return ([s[114:119] for s in sequences], [s[132:139] for s in sequences])


def describe(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return dict(n=int(values.size), mean=float(values.mean()), median=float(np.median(values)))


def paired(a, b, generator, draws=20000, tail=.025):
    delta = np.asarray(a, float) - np.asarray(b, float)
    index = np.stack([generator.integers(0, len(delta), len(delta)) for _ in range(draws)])
    low, high = np.quantile(delta[index].mean(axis=1), [tail, 1 - tail])
    return dict(n=int(len(delta)), mean=float(delta.mean()), median=float(np.median(delta)),
                wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()), low=float(low), high=float(high))


def main():
    data = {name: rows(ROOT / path) for name, path in INPUTS.items()}
    # The frozen splits index N and S rows in candidate_id order
    # (spearman_gain_20261109_r1.protocol.inputs), not in workbook order.
    for name in ('N', 'G'):
        data[name].sort(key=lambda r: r['candidate_id'])
    supplement = rows(ROOT / S_FILE)
    supplement.sort(key=lambda r: r['candidate_id'])
    order = ['D0', 'N', 'G']
    frame = [dict(record, source=name) for name in order for record in data[name]]
    sequences = [r['Sequence'] for r in frame]
    labels = np.asarray([float(r['gbsa']) for r in frame])
    sources = np.asarray([r['source'] for r in frame])
    code = np.asarray([['ACGU'.index(s[p - 1]) for p in POSITIONS] for s in sequences], dtype=np.uint8)
    fragment_a, fragment_b = fragments(sequences)
    groups = np.asarray(fragment_a)
    assert len(frame) == 5265 and len(set(sequences)) == 5265

    # ---- exact regeneration of the frozen splits -------------------------------
    frozen = read(REGISTRY)
    frozen = {stage: {task: {int(spec['seed']): spec for spec in frozen[stage][task]} for task in TASKS}
              for stage in RANGES}
    checks = 0
    for stage, starts in RANGES.items():
        count = 30 if stage == 'development' else 100
        for task, start in zip(TASKS, starts):
            for seed in range(start, start + count):
                spec = split(task, seed, sources, groups)
                saved = frozen[stage][task][seed]
                base_train = [i for i in spec['train'] if sources[i] != 'G']
                expected = saved['D0'] + saved['N']
                assert sorted(frame[i]['candidate_id'] for i in base_train) == \
                       sorted(frame[i]['candidate_id'] for i in expected), (stage, task, seed)
                assert sorted(frame[i]['candidate_id'] for i in spec['test']) == \
                       sorted(frame[i]['candidate_id'] for i in saved['test']), (stage, task, seed)
                s_range = set(range(2904, 2904 + len(supplement)))
                assert set(saved['S']) <= s_range, (stage, task, seed)
                assert len(set(saved['S'])) == len(saved['S']), (stage, task, seed)
                if task != 'A_GROUP':
                    assert set(saved['S']) == s_range, (stage, task, seed)
                checks += 1
    assert checks == 390

    g_index = np.flatnonzero(sources == 'G')
    d0_index = np.flatnonzero(sources == 'D0')
    n_index = np.flatnonzero(sources == 'N')

    def coverage(train_index, test_index):
        train_a = {fragment_a[i] for i in train_index}
        train_b = {fragment_b[i] for i in train_index}
        test_a = [fragment_a[i] for i in test_index]
        test_b = [fragment_b[i] for i in test_index]
        return dict(A_seen=float(np.mean([a in train_a for a in test_a])),
                    B_seen=float(np.mean([b in train_b for b in test_b])))

    records = []
    generator = np.random.default_rng(2026112301)
    for stage, starts in RANGES.items():
        count = 30 if stage == 'development' else 100
        for task, start in zip(TASKS, starts):
            for seed in range(start, start + count):
                spec = split(task, seed, sources, groups)
                base = np.asarray([i for i in spec['train']])
                plus = np.asarray([*spec['train'], *g_index.tolist()])
                test = np.asarray(spec['test'])
                near_base = nearest(code[test], code[base])
                near_plus = nearest(code[test], code[plus])
                cover_base = coverage(base, test)
                cover_plus = coverage(plus, test)
                records.append(dict(
                    stage=stage, task=task, seed=seed, n_train_base=len(base), n_train_plus=len(plus),
                    n_test=len(test),
                    A_seen_base=cover_base['A_seen'], A_seen_plus=cover_plus['A_seen'],
                    B_seen_base=cover_base['B_seen'], B_seen_plus=cover_plus['B_seen'],
                    B_unseen_base=1 - cover_base['B_seen'], B_unseen_plus=1 - cover_plus['B_seen'],
                    distance_mean_base=float(near_base.mean()), distance_mean_plus=float(near_plus.mean()),
                    distance_median_base=float(np.median(near_base)),
                    distance_median_plus=float(np.median(near_plus)),
                    frac_within1_base=float((near_base <= 1).mean()),
                    frac_within1_plus=float((near_plus <= 1).mean()),
                    frac_within2_base=float((near_base <= 2).mean()),
                    frac_within2_plus=float((near_plus <= 2).mean()),
                    frac_within3_base=float((near_base <= 3).mean()),
                    frac_within3_plus=float((near_plus <= 3).mean()),
                    distance_improved=float((near_plus < near_base).mean())))
    table(OUT / 'split_coverage.csv', records)

    summary, pairs = {}, {}
    for stage in RANGES:
        summary[stage] = {}
        for task in TASKS:
            subset = [r for r in records if r['stage'] == stage and r['task'] == task]
            summary[stage][task] = {
                key: describe([r[key] for r in subset])
                for key in ('A_seen_base', 'A_seen_plus', 'B_seen_base', 'B_seen_plus',
                            'B_unseen_base', 'B_unseen_plus', 'distance_mean_base', 'distance_mean_plus',
                            'frac_within1_base', 'frac_within1_plus', 'frac_within3_base',
                            'frac_within3_plus', 'distance_improved')}
            pairs[stage + '_' + task] = {
                key: paired([r[key + '_plus'] for r in subset], [r[key + '_base'] for r in subset], generator)
                for key in ('B_seen', 'A_seen', 'distance_mean', 'frac_within1')}
    write(OUT / 'split_summary.json', dict(stages=summary, paired=pairs,
                                           splits_verified_against_frozen_registry=checks))

    # ---- global fragment space -------------------------------------------------
    s_fragments = fragments([r['Sequence'] for r in supplement])
    b_d0 = set(fragment_b[i] for i in d0_index)
    b_n = set(fragment_b[i] for i in n_index)
    b_s = set(s_fragments[1])
    b_g = set(fragment_b[i] for i in g_index)
    a_d0 = set(fragment_a[i] for i in d0_index)
    a_n = set(fragment_a[i] for i in n_index)
    a_s = set(s_fragments[0])
    a_g = set(fragment_a[i] for i in g_index)
    space = dict(
        A=dict(space_size=4 ** 5, D0=len(a_d0), N=len(a_n), S=len(a_s), G=len(a_g),
               D0N=len(a_d0 | a_n), D0N_G=len(a_d0 | a_n | a_g),
               D0_covered_by_G=len(a_d0 & a_g), G_new_vs_D0N=len(a_g - a_d0 - a_n)),
        B=dict(space_size=4 ** 7, D0=len(b_d0), N=len(b_n), S=len(b_s), G=len(b_g),
               D0N=len(b_d0 | b_n), D0N_G=len(b_d0 | b_n | b_g),
               D0_covered_by_G=len(b_d0 & b_g), G_new_vs_D0N=len(b_g - b_d0 - b_n)),
        combinations=dict(D0=len(set(zip(fragment_a[i], fragment_b[i]) for i in d0_index)),
                          N=len(set(zip(fragment_a[i], fragment_b[i]) for i in n_index)),
                          G=len(set(zip(fragment_a[i], fragment_b[i]) for i in g_index))))
    write(OUT / 'fragment_space.json', space)

    # ---- how does fragment coverage relate to observed label differences? ------
    # Within-D0 description only: mean |gbsa difference| of pairs sharing the B
    # fragment versus pairs that do not. Not a prediction-quality claim.
    within = []
    for i in d0_index[:400]:
        for j in d0_index:
            if i == j:
                continue
            within.append((abs(labels[i] - labels[j]),
                           int(fragment_a[i] == fragment_a[j]), int(fragment_b[i] == fragment_b[j])))
    within = np.asarray(within)
    description = dict(
        d0_pair_rows=int(len(within)),
        mean_abs_label_difference=dict(
            same_B=float(within[within[:, 2] == 1, 0].mean()) if (within[:, 2] == 1).any() else None,
            different_B=float(within[within[:, 2] == 0, 0].mean()),
            same_A=float(within[within[:, 1] == 1, 0].mean()) if (within[:, 1] == 1).any() else None,
            different_A=float(within[within[:, 1] == 0, 0].mean())),
        spearman_same_B_vs_abs_diff=float(np.corrcoef(rankdata(within[:, 2]), rankdata(within[:, 0]))[0, 1]))

    # ---- assemble the machine-readable summary ---------------------------------
    report = dict(
        tag=TAG, date='2026-11-23',
        status='DIAGNOSTIC_ONLY_NO_MODEL_CALL',
        rows=dict(D0=len(d0_index), N=len(n_index), S=len(supplement), G=len(g_index),
                  D0N=len(d0_index) + len(n_index), D0NG=len(d0_index) + len(n_index) + len(g_index)),
        training_arm_definition=dict(base='D0 fold train + N 900 (P_B training set)',
                                     plus='same fold train + N 900 + G 2361',
                                     S379='excluded: earlier comparison found no additional gain'),
        fragment_space=space, label_difference_evidence=description,
        splits=dict(regenerated=checks, tasks=TASKS, ranges=RANGES),
        scope='Coverage and distance geography of the training set only. It is not a prediction-'
              'quality estimate and cannot substitute for a same-split model comparison.',
        model_calls_added=0, R_labels_read=False)
    write(OUT / 'summary.json', report)

    print(json.dumps(dict(B=space['B'], A=space['A'],
                          OLD_confirmation=pairs['confirmation_OLD'],
                          NEW_confirmation=pairs['confirmation_NEW'],
                          A_GROUP_confirmation=pairs['confirmation_A_GROUP']), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
