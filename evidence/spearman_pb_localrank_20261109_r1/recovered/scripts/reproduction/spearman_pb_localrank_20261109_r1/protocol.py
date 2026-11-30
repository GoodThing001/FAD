"""Frozen inputs, paired partitions, categorical representation and rank target."""

from pathlib import Path
import re
import time

import numpy as np
from scipy.stats import rankdata

from scripts.reproduction.spearman_relations_20261109_r1.protocol import (
    INPUTS, POSITIONS, _input_records, load_data, read, write, digest,
)
from scripts.reproduction.spearman_gain_20261109_r1.protocol import (
    metrics, paired, spearman, split as previous_split,
)

ROOT = Path(__file__).resolve().parents[3]
TAG = 'spearman_pb_localrank_20261109_r1'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
EVIDENCE = ROOT / 'evidence' / TAG
TASKS = ('OLD', 'NEW', 'A_GROUP')
ARMS = ('P_B', 'P_B_B2', 'P_B_RANK')
CANDIDATES = ARMS[1:]
FINAL_SEED = 20261030
SEED_STARTS = dict(zip(TASKS, (51109001, 51209001, 51309001)))
LIMITS = {'contexts_attempted': 273, 'predicts_attempted': 279, 'views_charged': 2232}
CAPS = {'contexts': 273, 'predictions': 279, 'views': 2232}


def encode_features(codes, arm):
    """Keep twelve site categories and add six position-specific B pairs."""
    codes = np.asarray(codes)
    assert arm in ARMS and codes.ndim == 2 and codes.shape[1] == 12
    assert np.issubdtype(codes.dtype, np.integer) and np.all((codes >= 0) & (codes < 4))
    c12 = np.asarray(list('ACGU'), dtype='<U1')[codes]
    if arm == 'P_B_B2':
        pairs = np.char.add(c12[:, 5:11], c12[:, 6:12])
        return np.column_stack((c12, pairs)).astype(object)
    return c12.astype(object)


def train_target(y, arm):
    """Fit percentile midranks only from the current training labels."""
    y = np.asarray(y, dtype=np.float64)
    assert arm in ARMS and y.ndim == 1 and y.size and np.isfinite(y).all()
    return (rankdata(y, method='average') - .5) / len(y) if arm == 'P_B_RANK' else y.copy()


def inverse_rank(score, y_train):
    """Training-only inverse interpolation for original-unit error metrics."""
    y = np.asarray(y_train, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    assert y.ndim == 1 and y.size and np.isfinite(y).all() and np.isfinite(score).all()
    knots_y, first = np.unique(y, return_index=True)
    knots_u = train_target(y, 'P_B_RANK')[first]
    assert np.all(np.diff(knots_u) > 0)
    return np.interp(score, knots_u, knots_y, left=knots_y[0], right=knots_y[-1])


def make_split(task, seed, sources, groups):
    spec = previous_split(task, int(seed), sources, groups, inner=False)
    assert spec.pop('S') == []
    spec.update(phase='development', train=spec['D0'] + spec['N'], model_seed=FINAL_SEED)
    validate_split(spec, sources, groups)
    return spec


def validate_split(spec, sources, groups):
    train, test = np.asarray(spec['train'], dtype=int), np.asarray(spec['test'], dtype=int)
    assert len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test)
    assert not np.intersect1d(train, test).size and spec['train'] == spec['D0'] + spec['N']
    assert spec['model_seed'] == FINAL_SEED
    assert set(sources[test]) == ({'D0'} if spec['task'] == 'OLD' else {'N'})
    if spec['task'] == 'OLD':
        assert len(spec['D0']) == 1603 and len(spec['N']) == 900 and len(test) == 401
    elif spec['task'] == 'NEW':
        assert len(spec['D0']) == 2004 and len(spec['N']) == 720 and len(test) == 180
    else:
        assert spec['task'] == 'A_GROUP'
        assert not set(groups[train]) & set(groups[test])
        assert set(groups[test]) == set(spec['test_A'])
        assert set(test) == set(np.flatnonzero((sources == 'N') & np.isin(groups, spec['test_A'])))


def seed_occupancy():
    requested = {seed for start in SEED_STARTS.values() for seed in range(start, start + 30)}
    pattern = re.compile(r'(?<![\d.])51[123]09[0-9]{3}(?![\d.])')
    scanned, findings = 0, []
    for path in sorted((ROOT / 'configs/experiments').rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.json', '.csv', '.txt', '.md'} or CFG in path.parents:
            continue
        scanned += 1
        used = sorted({int(v.group()) for v in pattern.finditer(path.read_text(encoding='utf-8-sig'))} & requested)
        if used:
            findings.append(dict(path=path.relative_to(ROOT).as_posix(), seeds=used))
    assert not findings, 'SPLIT_SEEDS_ALREADY_OCCUPIED:' + repr(findings)
    return dict(status='PASS', scope='configs/experiments', scanned_files=scanned,
                requested_count=90, starts=SEED_STARTS, matches=findings)


def prepare():
    """Freeze a new task once without resetting an existing accounting origin."""
    plan_path = CFG / 'frozen_plan.json'
    targets = [plan_path, CFG / 'splits.json', CFG / 'execute.json', EVIDENCE / 'input_admission.json']
    if any(path.exists() for path in targets):
        assert all(path.is_file() for path in targets), 'INCOMPLETE_PREPARATION'
        existing = read(plan_path)
        assert existing['task'] == TAG and existing['limits'] == LIMITS and existing['arms'] == list(ARMS)
        return existing
    started = time.time()
    prior = read(ROOT / 'configs/experiments/spearman_gain_20261109_r1/protocol.json')
    records, reference, hashes = _input_records()
    occupancy = seed_occupancy()
    frame, codes = load_data()
    sources, groups = frame['source'].to_numpy(), frame['A'].to_numpy()
    splits = {'development': {task: [make_split(task, seed, sources, groups)
                                     for seed in range(start, start + 30)]
                              for task, start in SEED_STARTS.items()}}
    plan = dict(
        task=TAG, dataset_id='fad_latest_20261021', inputs=INPUTS, input_sha256=hashes,
        sources={'D0': 2004, 'N': 900, 'R_identity_only': 100}, reference=reference,
        positions_1based=POSITIONS, identity_root=prior['identity_root'], TabPFN=prior['TabPFN'],
        arms=ARMS, baselines=['P_B'], candidates=CANDIDATES, primary_baseline='P_B',
        candidate_configs={
            'P_B': dict(representation='C12', categorical_indices=list(range(12)), target='original gbsa'),
            'P_B_B2': dict(representation='C12_plus_six_adjacent_B_pairs', categorical_indices=list(range(18)),
                           pair_positions_1based=[[p, p + 1] for p in range(133, 139)], target='original gbsa'),
            'P_B_RANK': dict(representation='C12', categorical_indices=list(range(12)),
                             target='(training_average_rank_minus_0.5)/training_count',
                             ranking_score='native mean in percentile-target space; lower is better',
                             original_unit_errors='linear inverse interpolation at unique training midrank/gbsa knots; endpoint clipping'),
        },
        final_seed=FINAL_SEED, split_seed_starts=SEED_STARTS, outer_splits_per_task=30,
        hyperparameter_search=False, feature_selection=False, inner_fits=0,
        final_model_fit_authorized=False, confirmation_authorized=False,
        limits=LIMITS, caps=CAPS, automatic_retries=0,
        call_allocation={'synthetic': {'contexts': 3, 'predicts': 9, 'views': 72},
                         'development': {'outer_splits': 90, 'arms': 3, 'contexts': 270,
                                         'predicts': 270, 'views': 2160}},
        synthetic={'training_rows': 2503, 'query_rows': 668, 'queries': ['original', 'fixed_single', 'changed_valid'],
                   'seed': 2026110911, 'labels': 'synthetic only', 'unknown_categories': 'legal categories withheld from training'},
        model_stage_seconds=86400, finalization_model_seconds=86400, active_wall_seconds=129600,
        started_unix=started, deadline_unix=started + 129600,
        gpu_processes=1, cpu_auxiliary_max=2, gpu_allocator_GiB=25, gpu_process_GiB=28,
        process_tree_rss_GiB=24, blas_threads=1,
        pilot={'splits_per_task': 2, 'included_in_main_matrix': True, 'safety_multiplier': 1.25,
               'delivery_reserve_seconds': 1800},
        bootstrap_draws=20000, statistical_seed=2026110912, development_statistical_seed=2026110912,
        development_tail=.0125, protection_tail=.025,
        min_old_delta=.005, protect_delta=-.01,
        primary_rule='OLD candidate minus P_B mean >= 0.005 and paired 97.5% interval lower > 0',
        protection_rule='NEW and A_GROUP paired 95% interval lower >= -0.01',
        decision_rule='report eligibility of both candidates; no automatic confirmation or deployment',
        rank_metrics='Spearman, top10 recall and best10 regret use native raw ranking scores',
        error_metrics='MAE and RMSE use original-unit predictions; rank-target arm uses frozen training-only inverse',
        R_labels_read=False, S_labels_read=False, training_order='D0 source order followed by N candidate_id order',
        cost_rule='physical attempt ledger and independent per-arm costs; no addition of nested and parent timings; missing cold time remains null',
        fixed_label_scope='2904 existing labels; repeated internal splits, not an independent external test',
    )
    counts = {task: [{'seed': s['seed'], 'train': len(s['train']), 'test': len(s['test']),
                     'D0_train': len(s['D0']), 'N_train': len(s['N'])} for s in splits['development'][task]]
              for task in TASKS}
    admission = dict(status='PASS', task=TAG, input_sha256=hashes,
                     rows={'D0': 2004, 'N': 900, 'R_identity_only': 100}, source_disjoint=True,
                     reference_scaffold='PASS', R_labels_read=False, S_labels_read=False,
                     seed_occupancy=occupancy, exact_split_checks='PASS', split_counts=counts,
                     representation_widths={arm: encode_features(codes, arm).shape[1] for arm in ARMS},
                     model_calls=0, started_unix=started)
    execute = dict(name=TAG, dataset_id='fad_latest_20261021',
                   entrypoint=f'scripts/reproduction/{TAG}/driver.py', arguments={'data': INPUTS['D0']},
                   acceptance={'expect_marker': 'DONE', 'expect_exit_code': 0, 'expected_rows': 1})
    write(EVIDENCE / 'input_admission.json', admission)
    write(CFG / 'splits.json', splits, indent=None)
    write(CFG / 'execute.json', execute)
    write(plan_path, plan)
    return plan


if __name__ == '__main__':
    import json
    plan = prepare()
    print(json.dumps({'task': TAG, 'limits': plan['limits'], 'started_unix': plan['started_unix']}))
