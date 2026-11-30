"""Data admission, paired partitions, and the fixed comparison contract."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from scripts.reproduction.spearman_gain_20261109_r1.protocol import (
    metrics, paired, spearman, split as previous_split,
)

ROOT = Path(__file__).resolve().parents[3]
TAG = 'spearman_relations_20261109_r1'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
EVIDENCE = ROOT / 'evidence' / TAG
PRIOR = ROOT / 'configs/experiments/spearman_gain_20261109_r1/protocol.json'
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
TASKS = ('OLD', 'NEW', 'A_GROUP')
BASELINES = ('T_B', 'P_B')
CANDIDATES = ('R_B225', 'R_BX540', 'RANK_BX540', 'RES_BX540')
ALPHAS = (1., 10., 100.)
RANK_REGULARIZATION = (.001, .01, .1)
FINAL_SEED = 20261030
LIMITS = {'contexts_attempted': 1952, 'predicts_attempted': 1952,
          'views_charged': 15616}
CPU_FIT_LIMIT = 5810
SEED_STARTS = {'development': (41109001, 41209001, 41309001),
               'confirmation': (42109001, 42209001, 42309001)}
INPUTS = {'D0': 'data/latest_20261021/dataset.csv',
          'N': 'data/experiments/real_label_gain_20261109/N.csv',
          'R': 'data/experiments/real_label_gain_20261109/R_identities.csv'}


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
    if isinstance(value, Path):
        return str(value)
    return value


def write(path, value, *, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False,
                                    indent=indent, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def _rows(path, expected_fields=None):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if expected_fields is not None:
            assert set(reader.fieldnames or ()) == set(expected_fields), 'INPUT_FIELDS'
        return list(reader)


def _input_records():
    previous = read(PRIOR)
    expected = previous['input_sha256']
    reference = read(ROOT / 'data/latest_20261021/reference.json')
    assert tuple(reference['mutation_positions_1based']) == POSITIONS
    assert reference['reference_sequence'] == previous['reference']['reference_sequence']
    pointer = read(ROOT / 'data/active_dataset.json')
    registry = [r for r in _rows(ROOT / 'data/registry.csv')
                if r['dataset_id'] == pointer['dataset_id']]
    assert pointer['dataset_id'] == 'fad_latest_20261021'
    assert pointer['path'] == INPUTS['D0'] and len(registry) == 1
    hashes = {name: digest(ROOT / path) for name, path in INPUTS.items()}
    assert hashes['D0'] == pointer['sha256'].lower() == registry[0]['sha256'].lower()
    assert all(hashes[name] == expected[name].lower() for name in INPUTS), 'INPUT_IDENTITY_CHANGED'
    records = {
        name: _rows(ROOT / INPUTS[name], ('candidate_id', 'Sequence', 'gbsa', 'dock', 'length'))
        for name in ('D0', 'N')
    }
    records['R'] = _rows(ROOT / INPUTS['R'], ('candidate_id', 'Sequence', 'code'))
    seen_ids, seen_sequences = set(), set()
    scaffold = reference['reference_sequence']
    invariant = [i for i in range(149) if i + 1 not in POSITIONS]
    for name, count in [('D0', 2004), ('N', 900), ('R', 100)]:
        assert len(records[name]) == count, 'INPUT_ROW_COUNT_' + name
        for row in records[name]:
            candidate, sequence = row['candidate_id'], row['Sequence']
            assert candidate and candidate not in seen_ids, 'DUPLICATE_ID'
            assert sequence not in seen_sequences, 'DUPLICATE_SEQUENCE'
            assert len(sequence) == 149 and set(sequence) <= set('ACGU'), 'SEQUENCE_FORMAT'
            assert all(sequence[j] == scaffold[j] for j in invariant), 'REFERENCE_SCAFFOLD'
            seen_ids.add(candidate)
            seen_sequences.add(sequence)
            if name == 'R':
                assert row['code'] == ''.join(sequence[j - 1] for j in POSITIONS)
            else:
                assert int(row['length']) == 149 and np.isfinite(float(row['gbsa']))
    records['N'].sort(key=lambda row: row['candidate_id'])
    return records, reference, hashes


def load_data():
    """Read only D0/N labels and the disjoint R identity list."""
    records, _, _ = _input_records()
    frame = pd.DataFrame([
        {'candidate_id': row['candidate_id'], 'Sequence': row['Sequence'],
         'gbsa': float(row['gbsa']), 'source': source,
         'A': row['Sequence'][114:119], 'B': row['Sequence'][132:139]}
        for source in ('D0', 'N') for row in records[source]
    ])
    encoded = np.asarray([
        ['ACGU'.index(sequence[position - 1]) for position in POSITIONS]
        for sequence in frame['Sequence']
    ], dtype=np.uint8)
    assert frame.shape[0] == 2904 and encoded.shape == (2904, 12)
    return frame, encoded


def derived_seed(seed, fold=0):
    return int(np.random.SeedSequence([int(seed), 20261109, int(fold)])
               .generate_state(1, dtype=np.uint32)[0])


def make_split(task, seed, sources, groups, *, phase):
    """Keep the prior outer split rule and cross-fit every training row."""
    spec = previous_split(task, int(seed), sources, groups, inner=False)
    assert spec.pop('S') == []
    train = np.asarray(spec['D0'] + spec['N'], dtype=np.int64)
    spec.update(phase=phase, train=train.tolist(), model_seed=FINAL_SEED)
    if task == 'A_GROUP':
        splitter = GroupKFold(n_splits=3)
        pairs = splitter.split(train, groups=groups[train])
    else:
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=derived_seed(seed))
        pairs = splitter.split(train, sources[train])
    score_source = 'D0' if task == 'OLD' else 'N'
    spec['inner'] = []
    for fold, (tr, va) in enumerate(pairs):
        itr, valid = train[tr], train[va]
        scored = valid[sources[valid] == score_source]
        assert len(scored) >= 2, 'INNER_SCORE_ROWS'
        item = dict(fold=fold, seed=derived_seed(seed, fold + 1),
                    model_seed=derived_seed(seed, fold + 1), train=itr.tolist(),
                    test=valid.tolist(), score_indices=scored.tolist())
        spec['inner'].append(item)
    validate_split(spec, sources, groups)
    return spec


def validate_split(spec, sources, groups):
    train, test = set(spec['train']), set(spec['test'])
    assert len(train) == len(spec['train']) and len(test) == len(spec['test'])
    assert train == set(spec['D0'] + spec['N']) and not train & test
    assert set(sources[list(test)]) == ({'D0'} if spec['task'] == 'OLD' else {'N'})
    if spec['task'] == 'OLD':
        assert len(spec['D0']) == 1603 and len(spec['N']) == 900 and len(test) == 401
    elif spec['task'] == 'NEW':
        assert len(spec['D0']) == 2004 and len(spec['N']) == 720 and len(test) == 180
    else:
        assert not set(groups[list(train)]) & set(groups[list(test)])
    validation_counts = Counter()
    for inner in spec['inner']:
        itrain, valid = set(inner['train']), set(inner['test'])
        assert not itrain & valid and itrain | valid == train
        assert not (itrain | valid) & test
        source = 'D0' if spec['task'] == 'OLD' else 'N'
        assert set(inner['score_indices']) == {i for i in valid if sources[i] == source}
        if spec['task'] == 'A_GROUP':
            assert not set(groups[list(itrain)]) & set(groups[list(valid)])
        validation_counts.update(valid)
    assert set(validation_counts) == train and set(validation_counts.values()) == {1}


def seed_occupancy():
    requested = {seed for phase, starts in SEED_STARTS.items() for start in starts
                 for seed in range(start, start + (30 if phase == 'development' else 100))}
    assert len(requested) == 390
    pattern = re.compile(r'(?<![\d.])(?:41[123]090[0-9]{2}|42[123]09[0-9]{3})(?![\d.])')
    findings, scanned = [], 0
    root = ROOT / 'configs/experiments'
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.json', '.csv', '.md', '.txt'}:
            continue
        if CFG in path.parents:
            continue
        scanned += 1
        content = path.read_text(encoding='utf-8-sig')
        used = sorted({int(match.group()) for match in pattern.finditer(content)} & requested)
        if used:
            findings.append(dict(path=path.relative_to(ROOT).as_posix(), seeds=used))
    assert not findings, 'NEW_SPLIT_SEEDS_ALREADY_OCCUPIED: ' + repr(findings)
    return dict(status='PASS', scope='configs/experiments', scanned_files=scanned,
                excluded_current_task=TAG, requested_count=len(requested), matches=findings,
                starts=SEED_STARTS, count_per_task={'development': 30, 'confirmation': 100})


def prepare():
    """Freeze once; repeated entry keeps the original accounting origin."""
    plan_path = CFG / 'frozen_plan.json'
    targets = [plan_path, CFG / 'splits.json', CFG / 'execute.json', EVIDENCE / 'input_admission.json']
    if any(path.exists() for path in targets):
        assert all(path.is_file() for path in targets), 'INCOMPLETE_PREPARATION_REQUIRES_REVIEW'
        existing = read(plan_path)
        assert existing['task'] == TAG and existing['limits'] == LIMITS
        return existing
    started = time.time()
    previous = read(PRIOR)
    records, reference, hashes = _input_records()
    occupancy = seed_occupancy()
    sources = np.asarray([source for source in ('D0', 'N') for _ in records[source]])
    groups = np.asarray([r['Sequence'][114:119] for source in ('D0', 'N') for r in records[source]])
    partitions = {
        phase: {task: [make_split(task, seed, sources, groups, phase=phase)
                       for seed in range(start, start + (30 if phase == 'development' else 100))]
                for task, start in zip(TASKS, starts)}
        for phase, starts in SEED_STARTS.items()
    }
    plan = dict(
        task=TAG, dataset_id='fad_latest_20261021', inputs=INPUTS,
        input_sha256=hashes, sources={'D0': 2004, 'N': 900, 'R_identity_only': 100},
        reference=reference, positions_1based=POSITIONS,
        TabICL=previous['TabICL'], TabPFN=previous['TabPFN'],
        identity_root=previous['identity_root'],
        baselines=BASELINES, candidates=CANDIDATES,
        candidate_configs={
            'R_B225': {'representation': 'B225', 'estimator': 'ridge', 'alpha_grid': ALPHAS},
            'R_BX540': {'representation': 'BX540', 'estimator': 'ridge', 'alpha_grid': ALPHAS},
            'RANK_BX540': {'representation': 'BX540', 'estimator': 'pairwise_logistic',
                           'regularization_grid': RANK_REGULARIZATION, 'maxiter': 100,
                           'nonconvergence': 'save optimizer evidence, mark NOT_COMPLETE, and stop; never exclude a lambda'},
            'RES_BX540': {'representation': 'BX540', 'estimator': 'ridge_residual',
                          'base': 'P_B', 'alpha': 100., 'shrinkage': .5,
                          'residual_target': 'true_gbsa_minus_training_OOF_P_B'},
        },
        alpha_grid=ALPHAS, rank_regularization_grid=RANK_REGULARIZATION,
        final_seed=FINAL_SEED, final_model_fit_authorized=False,
        split_seed_ranges=SEED_STARTS,
        inner_rule={'folds': 3, 'OLD_NEW': 'StratifiedKFold by D0/N source',
                    'A_GROUP': 'GroupKFold by positions 115-119',
                    'fit_rows': 'all inner-training D0+N',
                    'score_rows': {'OLD': 'D0 validation rows', 'NEW': 'N validation rows',
                                   'A_GROUP': 'N validation rows'},
                    'hyperparameter_tie_break': 'largest regularization within 1e-12 of best mean Spearman',
                    'OOF': 'exactly one prediction per outer-training row; no outer-test rows'},
        limits=LIMITS, cpu_fit_limit=CPU_FIT_LIMIT,
        call_allocation={'synthetic': {'contexts': 2, 'predicts': 2, 'views': 16},
                         'development': {'outer_splits': 90, 'contexts_per_split': 5,
                                         'cpu_fits_per_split_max': 31},
                         'confirmation': {'outer_splits': 300, 'contexts_per_split_max': 5,
                                          'cpu_fits_per_split_max': 10},
                         'cpu_synthetic_fit_allowance': 20,
                         'outer_gpu_contexts': ['T_B', 'P_B', 'P_B_OOF_0', 'P_B_OOF_1', 'P_B_OOF_2']},
        model_stage_seconds=24 * 3600, finalization_model_seconds=24 * 3600,
        active_wall_seconds=36 * 3600, started_unix=started,
        deadline_unix=started + 36 * 3600,
        gpu_processes=1, gpu_allocator_GiB=25, process_tree_rss_GiB=24, blas_threads=1,
        automatic_retries=0, bootstrap_draws=20000,
        development_statistical_seed=2026110902, confirmation_statistical_seed=2026110903,
        development_tail=.05 / (2 * len(CANDIDATES)), confirmation_tail=.025,
        min_old_delta=.005, protect_delta=-.01,
        protection_rule='NEW and A_GROUP paired 95% interval lower bound >= -0.01',
        primary_baseline='P_B', secondary_baseline='T_B',
        development_selection='one eligible candidate with greatest OLD mean; frozen candidate order breaks ties',
        confirmation_policy='confirm only selected candidate; no replacement after failure',
        fixed_label_scope='2904 existing labels; internal split confirmation',
        R_labels_read=False, S_labels_read=False,
        training_order='D0 original row order within split, then N by candidate_id',
        full_batch_queries=True,
    )
    counts = {
        phase: {task: [{'seed': spec['seed'], 'train': len(spec['train']), 'test': len(spec['test']),
                        'inner_train': [len(f['train']) for f in spec['inner']],
                        'inner_query': [len(f['test']) for f in spec['inner']],
                        'inner_scored': [len(f['score_indices']) for f in spec['inner']]}
                       for spec in partitions[phase][task]] for task in TASKS}
        for phase in SEED_STARTS
    }
    admission = dict(status='PASS', task=TAG, input_sha256=hashes,
                     rows={'D0': 2004, 'N': 900, 'R_identity_only': 100},
                     source_disjoint=True, scaffold_valid=True, reference_positions=POSITIONS,
                     R_labels_read=False, S_labels_read=False, seed_occupancy=occupancy,
                     exact_split_checks='PASS', all_training_rows_have_one_inner_validation_assignment=True,
                     split_counts=counts, started_unix=started, new_model_calls=0)
    execute = dict(name=TAG, dataset_id='fad_latest_20261021',
                   entrypoint=f'scripts/reproduction/{TAG}/driver.py',
                   arguments={'data': INPUTS['D0']},
                   acceptance={'expect_marker': 'DONE', 'expect_exit_code': 0, 'expected_rows': 1})
    write(EVIDENCE / 'input_admission.json', admission)
    write(CFG / 'splits.json', partitions, indent=None)
    write(CFG / 'execute.json', execute)
    write(plan_path, plan)
    return plan


if __name__ == '__main__':
    frozen = prepare()
    print(json.dumps({'task': TAG, 'config': str(CFG / 'frozen_plan.json'),
                      'started_unix': frozen['started_unix'], 'limits': frozen['limits']},
                     ensure_ascii=False))
