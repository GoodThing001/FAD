"""Independent saved-record reconstruction, decisions, and Chinese delivery."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone, timedelta
from itertools import combinations, product
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, pearsonr

from .protocol import CFG, OUT, ROOT, TASKS, CANDIDATES, read, write


METRICS = ('spearman', 'top10_recall', 'best10_regret', 'MAE', 'RMSE')
LOWER_IS_BETTER = {'best10_regret', 'MAE', 'RMSE'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _close(actual, expected, name, *, atol=1e-10, rtol=1e-10):
    actual, expected = np.asarray(actual), np.asarray(expected)
    _require(actual.shape == expected.shape, name + ':shape')
    _require(np.isfinite(actual).all() and np.isfinite(expected).all(), name + ':nonfinite')
    _require(np.allclose(actual, expected, atol=atol, rtol=rtol), name + ':values')


def _metrics(y, prediction, ids):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    _require(y.shape == prediction.shape and y.ndim == 1, 'metric_shape')
    _require(np.isfinite(y).all() and np.isfinite(prediction).all(), 'metric_nonfinite')
    reason = ('constant_truth' if np.ptp(y) == 0 else
              'constant_prediction' if np.ptp(prediction) == 0 else None)
    sp = None if reason else float(pearsonr(rankdata(y), rankdata(prediction)).statistic)
    k = math.ceil(len(y) / 10)
    correct = np.lexsort((ids, y))[:k]
    ranked = np.lexsort((ids, prediction))
    return dict(spearman=sp, top10_recall=len(set(correct) & set(ranked[:k])) / k,
                best10_regret=float(y[ranked[:10]].min() - y.min()),
                MAE=float(np.mean(np.abs(prediction-y))),
                RMSE=float(np.sqrt(np.mean((prediction-y)**2))), undefined_reason=reason)


def _data_and_features():
    plan = read(CFG / 'frozen_plan.json')
    d0 = pd.read_csv(ROOT / plan['inputs']['D0'], usecols=['candidate_id', 'Sequence', 'gbsa'])
    new = pd.read_csv(ROOT / plan['inputs']['N'], usecols=['candidate_id', 'Sequence', 'gbsa'])
    new = new.sort_values('candidate_id')
    frame = pd.concat([d0.assign(source='D0'), new.assign(source='N')], ignore_index=True)
    _require(len(d0) == 2004 and len(new) == 900, 'analysis_input_size')
    _require(frame.candidate_id.is_unique and frame.Sequence.is_unique, 'analysis_identity_unique')
    positions = np.asarray(plan['positions_1based'], int)-1
    codes = np.array([['ACGU'.index(s[i]) for i in positions] for s in frame.Sequence])
    # Build the fixed mathematical basis independently of the fitting module.
    contrast = np.zeros((4, 3), float)
    for column in range(3):
        contrast[:column+1, column] = 1
        contrast[column+1, column] = -(column+1)
        contrast[:, column] *= np.sqrt(4 / np.sum(contrast[:, column]**2))
    main = contrast[codes]
    bb = list(combinations(range(5, 12), 2))
    ab = list(product(range(5), range(5, 12)))
    pieces = [main.reshape(len(codes), 36)]
    for i, j in bb + ab:
        pieces.append((main[:, i, :, None] * main[:, j, None, :]).reshape(len(codes), 9))
    features = np.concatenate(pieces, axis=1)
    return plan, frame, codes, {'B225': features[:, :225], 'BX540': features}


def _partition(spec, frame):
    train, test = np.asarray(spec['train'], int), np.asarray(spec['test'], int)
    _require(len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test), 'duplicate_partition')
    _require(not np.intersect1d(train, test).size, 'outer_overlap')
    _require(np.array_equal(train, np.asarray(spec['D0'] + spec['N'])), 'outer_training_order')
    _require(frame.iloc[test].source.eq('D0' if spec['task'] == 'OLD' else 'N').all(), 'outer_source')
    groups = frame.Sequence.str.slice(114, 119).to_numpy()
    if spec['task'] == 'A_GROUP':
        _require(not set(groups[train]) & set(groups[test]), 'outer_A_overlap')
    counts = Counter()
    for inner in spec['inner']:
        tr, te = np.asarray(inner['train'], int), np.asarray(inner['test'], int)
        _require(not np.intersect1d(tr, te).size, 'inner_overlap')
        _require(set(tr) | set(te) == set(train), 'inner_training_scope')
        _require(not set(np.r_[tr, te]) & set(test), 'inner_outer_test_overlap')
        wanted = te[frame.iloc[te].source.to_numpy() == ('D0' if spec['task'] == 'OLD' else 'N')]
        _require(np.array_equal(wanted, inner['score_indices']), 'inner_score_scope')
        if spec['task'] == 'A_GROUP':
            _require(not set(groups[tr]) & set(groups[te]), 'inner_A_overlap')
        counts.update(te)
    _require(set(counts) == set(train) and set(counts.values()) == {1}, 'OOF_partition_once')


def _load_prediction(folder, train, test, y, ids):
    with np.load(folder / 'predictions.npz', allow_pickle=False) as handle:
        arrays = {key: handle[key].copy() for key in handle.files}
    _require(np.array_equal(arrays['train'], train), str(folder) + ':train')
    _require(np.array_equal(arrays['test'], test), str(folder) + ':test')
    _require(np.array_equal(arrays['test_ids'], ids[test]), str(folder) + ':IDs')
    _close(arrays['truth'], y[test], str(folder) + ':truth', atol=1e-12, rtol=0)
    _require(arrays['prediction'].shape == (len(test),) and np.isfinite(arrays['prediction']).all(),
             str(folder) + ':prediction')
    return arrays


def _gpu(folder, train, test, y, ids, codes, family, audit):
    arrays = _load_prediction(folder, train, test, y, ids)
    complete = read(folder / 'complete.json')
    cost = read(folder / 'cost.json')
    _require(cost['status'] == 'COMPLETE', str(folder) + ':GPU_cost_status')
    _require(complete['views'] == 8, str(folder) + ':logical_view_count')
    _require(arrays['raw_views'].shape == (8, len(test)), str(folder) + ':raw_views')
    _close(arrays['raw_views'].mean(axis=0), arrays['prediction'], str(folder) + ':eight_view_mean',
           atol=1e-5, rtol=1e-5)
    before, after = read(folder / 'training_state_before.json'), read(folder / 'training_state_after.json')
    _require(before == after, str(folder) + ':training_state_mutation')
    for key in ('mean', 'scale', 'categories' if family == 'PFN' else 'active_width'):
        _require(before[key] == complete['state'][key], str(folder) + ':complete_training_' + key)
    with np.load(folder / 'training_arrays_before.npz', allow_pickle=False) as a, \
            np.load(folder / 'training_arrays_after.npz', allow_pickle=False) as b:
        _require(set(a.files) == set(b.files), str(folder) + ':training_array_keys')
        expected_keys = ({f'{prefix}_{i}' for prefix in ('X_train', 'y_train') for i in range(8)}
                         if family == 'PFN' else {'X_train'})
        _require(set(a.files) == expected_keys, str(folder) + ':training_array_schema')
        for key in a.files:
            left, right = a[key], b[key]
            _require(left.shape == right.shape and left.dtype == right.dtype, str(folder) + ':training_array_shape_' + key)
            equal = (np.array_equal(left, right, equal_nan=True) if left.dtype.kind in 'fc'
                     else np.array_equal(left, right))
            _require(equal, str(folder) + ':training_array_changed_' + key)
    target = y[train].astype(np.float32).astype(float) if family == 'ICL' else y[train]
    _close(np.asarray(before['mean']).ravel(), [target.mean()], str(folder) + ':target_mean', atol=1e-10)
    scale = target.std() or 1.
    _close(np.asarray(before['scale']).ravel(), [scale], str(folder) + ':target_scale', atol=1e-10)
    if family == 'PFN':
        _require(before['categorical_indices'] == list(range(12)) and before['n_estimators'] == 8
                 and before['precision'] == 'torch.float32', str(folder) + ':native_configuration')
        letters = np.array(list('ACGU'))[codes[train]]
        _require(len(before['categories']) == 12, str(folder) + ':category_count')
        for j, category in enumerate(before['categories']):
            _require(set(category) == set(letters[:, j]), str(folder) + ':training_categories')
    audit['GPU_saved_units'] += 1
    audit['views_checked'] += 8
    audit['unchanged_training_array_snapshots'] += 1
    return arrays


def _cpu(folder, x, target, query, expected_value, rank, expected_seed, audit):
    state = read(folder / 'state.json')
    cost = read(folder / 'cost.json')
    _require(cost['status'] == 'COMPLETE', str(folder) + ':CPU_cost_status')
    with np.load(folder / 'prediction.npz', allow_pickle=False) as handle:
        recorded = handle['prediction'].copy()
    stats = state['training_statistics']
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    constant = np.ptp(x, axis=0) == 0
    mean[constant] = x[0, constant]
    std[constant] = 0
    scale = np.where(constant, 1., std)
    for key, value in [('x_mean', mean), ('x_std', std), ('x_scale', scale)]:
        _close(stats[key], value, str(folder) + ':' + key)
    _require(np.array_equal(stats['constant_columns'], constant), str(folder) + ':constant_columns')
    _require(stats['n_train'] == len(target) and stats['n_features'] == x.shape[1] and stats['ddof'] == 0,
             str(folder) + ':statistics_schema')
    _close([stats['y_mean'], stats['y_std'], stats['y_scale']],
           [target.mean(), target.std(), target.std() or 1.], str(folder) + ':target_statistics')
    z, q = (x-mean)/scale, (query-mean)/scale
    beta = np.asarray(state['coefficients'], float)
    _require(beta.shape == (x.shape[1],) and np.isfinite(beta).all(), str(folder) + ':coefficients')
    if rank:
        _require(state['reg'] == expected_value and state['seed'] == expected_seed, str(folder) + ':rank_parameters')
        _require(state['optimizer']['success'] and state['optimizer']['options']['maxiter'] == 100,
                 str(folder) + ':rank_nonconvergence')
        left, right = np.asarray(state['pair_left'], int), np.asarray(state['pair_right'], int)
        sign = np.asarray(state['pair_sign'], float)
        _require(len(left) == len(right) == len(sign) == state['pair_count'], str(folder) + ':pair_shapes')
        _require(0 < len(left) <= 16384 and np.all((left >= 0) & (left < right) & (right < len(target))),
                 str(folder) + ':pair_scope')
        _require(len(np.unique(left*len(target)+right)) == len(left), str(folder) + ':pair_unique')
        _require(np.array_equal(sign, np.sign(target[left]-target[right])) and np.isin(sign, [-1., 1.]).all(),
                 str(folder) + ':pair_direction')
        _, multiplicities = np.unique(target, return_counts=True)
        population = len(target)*(len(target)-1)//2 - int(np.sum(multiplicities*(multiplicities-1)//2))
        _require(state['eligible_pair_population'] == population and len(left) == min(16384, population),
                 str(folder) + ':pair_budget')
        scores = z @ beta
        margins = sign*(scores[left]-scores[right])
        objective = np.logaddexp(0., -margins).mean() + .5*expected_value*np.dot(beta, beta)
        edge = -sign*expit(-margins)/len(left)
        node = np.bincount(left, weights=edge, minlength=len(target))-np.bincount(right, weights=edge, minlength=len(target))
        gradient = z.T @ node + expected_value*beta
        _close([state['optimizer']['objective'], state['optimizer']['gradient_inf_norm']],
               [objective, np.max(np.abs(gradient))], str(folder) + ':saved_objective_gradient', atol=1e-8)
        calibration = state['calibration']
        score_std = scores.std()
        slope = target.std()/(score_std or 1.)
        intercept = target.mean()-slope*scores.mean()
        _close([calibration['score_mean'], calibration['score_std'], calibration['slope'], calibration['intercept']],
               [scores.mean(), score_std, slope, intercept], str(folder) + ':train_calibration')
        reconstructed = intercept + slope*(q @ beta)
    else:
        _require(state['alpha'] == expected_value and state['intercept_penalized'] is False,
                 str(folder) + ':ridge_parameters')
        intercept = float(state['intercept_standardized'])
        normalized_y = (target-stats['y_mean'])/stats['y_scale']
        gradient = z.T @ (z @ beta+intercept-normalized_y) + expected_value*beta
        relative_gradient = np.max(np.abs(gradient))/(1.+np.max(np.abs(z.T @ normalized_y)))
        _require(relative_gradient <= 1e-8 and abs(np.mean(z @ beta+intercept-normalized_y)) <= 1e-8,
                 str(folder) + ':ridge_normal_equations')
        reconstructed = stats['y_mean']+stats['y_scale']*(q @ beta+intercept)
    _close(recorded, reconstructed, str(folder) + ':coefficient_reconstruction', atol=1e-7, rtol=1e-8)
    audit['CPU_saved_fits'] += 1
    audit['maximum_CPU_prediction_difference'] = max(audit['maximum_CPU_prediction_difference'],
                                                   float(np.max(np.abs(recorded-reconstructed))))
    return recorded, state


def _grid(folder, spec, arm, features, y, ids, audit):
    rank = arm == 'RANK_BX540'
    grid = [.001, .01, .1] if rank else [1., 10., 100.]
    recorded_selection = read(folder / 'selection.json')
    values = []
    for value in grid:
        scores = []
        for k, split in enumerate(spec['inner']):
            tr, te = np.asarray(split['train'], int), np.asarray(split['test'], int)
            inner_folder = folder / 'tuning' / str(value) / str(k)
            partition = read(inner_folder / 'partition.json')
            for key in ('train', 'test', 'score_indices', 'fold', 'seed', 'model_seed'):
                _require(partition[key] == split[key], str(inner_folder) + ':partition_' + key)
            prediction, _ = _cpu(inner_folder, features[tr], y[tr], features[te], value, rank, split['seed'], audit)
            selected = np.isin(te, split['score_indices'])
            score = _metrics(y[te[selected]], prediction[selected], ids[te[selected]])['spearman']
            _require(score is not None, str(inner_folder) + ':undefined_tuning')
            _close(partition['score'], score, str(inner_folder) + ':recorded_score', atol=1e-12)
            scores.append(score)
        values.append(dict(value=value, folds=scores, mean_spearman=float(np.mean(scores))))
    _require([item['value'] for item in recorded_selection['grid']] == grid, str(folder) + ':grid')
    for computed, recorded in zip(values, recorded_selection['grid']):
        _close(computed['folds'], recorded['folds'], str(folder) + ':fold_scores', atol=1e-12)
        _close(computed['mean_spearman'], recorded['mean_spearman'], str(folder) + ':mean_score', atol=1e-12)
    best = max(item['mean_spearman'] for item in values)
    chosen = max(item['value'] for item in values if item['mean_spearman'] >= best-1e-12)
    _require(recorded_selection['chosen'] == chosen, str(folder) + ':train_only_selection')
    train, test = np.asarray(spec['train'], int), np.asarray(spec['test'], int)
    prediction, state = _cpu(folder / 'fit', features[train], y[train], features[test], chosen, rank, 20261030, audit)
    arrays = _load_prediction(folder, train, test, y, ids)
    complete = read(folder / 'complete.json')
    _require(complete['chosen'] == chosen and complete['state'] == state, str(folder) + ':complete_state')
    _close(arrays['prediction'], prediction, str(folder) + ':outer_prediction', atol=1e-12)
    audit['selected_hyperparameters_checked'] += 1
    return arrays


def _residual(folder, spec, features, y, ids, codes, baseline, audit):
    train, test = np.asarray(spec['train'], int), np.asarray(spec['test'], int)
    oof = np.full(len(y), np.nan)
    seen = np.zeros(len(y), int)
    for k, split in enumerate(spec['inner']):
        tr, te = np.asarray(split['train'], int), np.asarray(split['test'], int)
        arrays = _gpu(folder / 'OOF' / str(k), tr, te, y, ids, codes, 'PFN', audit)
        attempt = read(folder / 'OOF' / str(k) / 'attempt.json')
        _require(attempt['model_seed'] == split['seed'], str(folder) + ':OOF_model_seed')
        oof[te] = arrays['prediction']
        seen[te] += 1
    _require(np.all(seen[train] == 1) and not seen[test].any(), str(folder) + ':OOF_once_and_isolated')
    residual = y[train]-oof[train]
    correction, state = _cpu(folder / 'fit', features[train], residual, features[test], 100., False, 20261030, audit)
    arrays = _load_prediction(folder, train, test, y, ids)
    _close(arrays['oof_train_prediction'], oof[train], str(folder) + ':OOF_alignment', atol=1e-12)
    _close(arrays['residual'], residual, str(folder) + ':OOF_residual', atol=1e-12)
    _close(arrays['baseline'], baseline, str(folder) + ':shared_P_B', atol=1e-12)
    _close(arrays['correction'], correction, str(folder) + ':correction', atol=1e-12)
    _require(float(arrays['shrinkage']) == .5, str(folder) + ':shrinkage')
    _close(arrays['prediction'], baseline+.5*correction, str(folder) + ':residual_composition', atol=1e-10)
    _require(read(folder / 'complete.json')['state'] == state, str(folder) + ':complete_state')
    audit['OOF_outer_training_rows'] += len(train)
    return arrays


def _paired(candidate, baseline, indices, tail, metric):
    a, b = np.asarray(candidate, float), np.asarray(baseline, float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(n=len(a), mean=None, median=None, wins=None, ties=None, losses=None,
                    low=None, high=None, tail=tail, reason='undefined_seed', interval='split_randomness_CI')
    delta = a-b
    low, high = np.quantile(delta[indices].mean(axis=1), [tail, 1-tail])
    beneficial = -delta if metric in LOWER_IS_BETTER else delta
    return dict(n=len(delta), mean=float(delta.mean()), median=float(np.median(delta)),
                wins=int((beneficial > 1e-12).sum()), ties=int((abs(beneficial) <= 1e-12).sum()),
                losses=int((beneficial < -1e-12).sum()), low=float(low), high=float(high), tail=tail,
                positive_means_better=metric not in LOWER_IS_BETTER,
                reason=None, interval='split_randomness_CI')


def analyze_phase(phase):
    """Audit a full phase from saved arrays; return its frozen advancement decision."""
    _require(phase in ('development', 'confirmation'), 'unknown_phase')
    started, cpu = time.perf_counter(), time.process_time()
    audit = dict(status='RUNNING', phase=phase, GPU_saved_units=0, views_checked=0,
                 unchanged_training_array_snapshots=0,
                 CPU_saved_fits=0, maximum_CPU_prediction_difference=0.,
                 selected_hyperparameters_checked=0, OOF_outer_training_rows=0,
                 new_fits=0, new_predictions=0, R_truth_read=False)
    rows = []
    try:
        plan, frame, codes, features = _data_and_features()
        splits = read(CFG / 'splits.json')[phase]
        if phase == 'development':
            candidates = list(CANDIDATES)
        else:
            selection = read(OUT / 'selected_candidate.json')
            candidates = [selection['candidate']]
            _require(candidates[0] in CANDIDATES, 'confirmation_candidate_identity')
        count = 30 if phase == 'development' else 100
        expected = count*len(TASKS)*(2+len(candidates))
        y, ids = frame.gbsa.to_numpy(float), frame.candidate_id.to_numpy(str)
        missing = []
        for task in TASKS:
            _require(len(splits[task]) == count, 'frozen_phase_size')
            for spec in splits[task]:
                for arm in ('T_B', 'P_B', *candidates):
                    path = OUT / 'units' / phase / task / str(spec['seed']) / arm
                    if not (path / 'complete.json').is_file() or not (path / 'predictions.npz').is_file():
                        missing.append(str(path.relative_to(ROOT)))
        audit['expected_outer_units'] = expected
        audit['missing_units'] = missing
        _require(not missing, 'incomplete_phase_matrix')
        for task in TASKS:
            for spec in splits[task]:
                _partition(spec, frame)
                train, test = np.asarray(spec['train'], int), np.asarray(spec['test'], int)
                root = OUT / 'units' / phase / task / str(spec['seed'])
                arrays_by_arm = {}
                for arm, family in (('T_B', 'ICL'), ('P_B', 'PFN')):
                    arrays_by_arm[arm] = _gpu(root / arm, train, test, y, ids, codes, family, audit)
                    attempt = read(root / arm / 'attempt.json')
                    _require(attempt['model_seed'] == 20261030, str(root / arm) + ':model_seed')
                for arm in candidates:
                    if arm == 'RES_BX540':
                        arrays_by_arm[arm] = _residual(root / arm, spec, features['BX540'], y, ids, codes,
                                                       arrays_by_arm['P_B']['prediction'], audit)
                    else:
                        mode = 'B225' if arm == 'R_B225' else 'BX540'
                        arrays_by_arm[arm] = _grid(root / arm, spec, arm, features[mode], y, ids, audit)
                for arm, arrays in arrays_by_arm.items():
                    result = _metrics(arrays['truth'], arrays['prediction'], arrays['test_ids'])
                    rows.append(dict(phase=phase, task=task, seed=spec['seed'], arm=arm,
                                     train_rows=len(train), query_rows=len(test), **result))
        metrics = pd.DataFrame(rows)
        _require(len(metrics) == expected, 'outer_metric_count')
        _require(metrics.spearman.notna().all(), 'undefined_outer_spearman')
        path = OUT / f'{phase}_metrics.csv'
        if path.exists():
            previous = pd.read_csv(path).set_index(['task', 'seed', 'arm'])
            current = metrics.set_index(['task', 'seed', 'arm'])
            _require(set(previous.index) == set(current.index), 'existing_metric_identity')
            _close(previous.loc[current.index, list(METRICS)], current[list(METRICS)], 'existing_metrics')
        metrics.to_csv(path, index=False, encoding='utf-8-sig')
        rng = np.random.default_rng(plan[phase+'_statistical_seed'])
        comparisons = []
        for task in TASKS:
            ordered_seeds = [spec['seed'] for spec in splits[task]]
            index = rng.integers(0, count, size=(plan['bootstrap_draws'], count))
            subset = metrics[metrics.task.eq(task)].set_index(['seed', 'arm'])
            for candidate in candidates:
                for baseline in ('P_B', 'T_B'):
                    for metric in METRICS:
                        tail = (plan['development_tail'] if phase == 'development' and task == 'OLD'
                                and baseline == 'P_B' and metric == 'spearman' else plan['confirmation_tail'])
                        a = [subset.loc[(seed, candidate), metric] for seed in ordered_seeds]
                        b = [subset.loc[(seed, baseline), metric] for seed in ordered_seeds]
                        comparisons.append(dict(phase=phase, task=task, candidate=candidate, baseline=baseline,
                                                metric=metric, **_paired(a, b, index, tail, metric)))
        pd.DataFrame(comparisons).to_csv(OUT / f'{phase}_paired_results.csv', index=False, encoding='utf-8-sig')
        eligibility = []
        for candidate in candidates:
            parts = {task: next(item for item in comparisons if item['candidate'] == candidate
                               and item['task'] == task and item['baseline'] == 'P_B'
                               and item['metric'] == 'spearman') for task in TASKS}
            passes = dict(OLD=parts['OLD']['mean'] >= plan['min_old_delta'] and parts['OLD']['low'] > 0,
                          NEW=parts['NEW']['low'] >= plan['protect_delta'],
                          A_GROUP=parts['A_GROUP']['low'] >= plan['protect_delta'])
            eligibility.append(dict(candidate=candidate, eligible=all(passes.values()), passes=passes,
                                    OLD_gain=parts['OLD']['mean'], comparisons=parts))
        if phase == 'development':
            eligible = [item for item in eligibility if item['eligible']]
            maximum = max((item['OLD_gain'] for item in eligible), default=None)
            selected = next((arm for arm in CANDIDATES for item in eligible
                             if item['candidate'] == arm and item['OLD_gain'] >= maximum-1e-12), None)
            status = 'COMPLETE_CANDIDATE_SELECTED' if selected else 'COMPLETE_NO_ELIGIBLE_CANDIDATE'
        else:
            selected = candidates[0]
            status = 'PASS_INTERNAL_CONFIRMATION' if eligibility[0]['eligible'] else 'COMPLETE_CONFIRMATION_NOT_PASSED'
        decision = dict(status=status, phase=phase, selected=selected, expected=expected, completed=len(rows),
                        numerical_complete=True, eligibility=eligibility, comparisons=comparisons,
                        final_model_fit_authorized=False, replacement_after_confirmation_failure=False)
        audit.update(status='PASS', completed_outer_units=len(rows), scientific_decision=status,
                     CPU_seconds=time.process_time()-cpu, wall_seconds=time.perf_counter()-started)
        write(OUT / f'{phase}_bootstrap_specification.json', dict(
            seed=plan[phase+'_statistical_seed'], generator='numpy.default_rng',
            draws=plan['bootstrap_draws'], task_order=TASKS, unit='paired_split',
            shared_indices_within_task=True, primary_OLD_tail=(plan['development_tail'] if phase == 'development' else .025),
            NEW_A_GROUP_protection_tail=.025, dependence='fixed input table; split_randomness_CI'))
        write(OUT / f'independent_{phase}_audit.json', audit)
        write(OUT / f'{phase}_decision.json', decision)
        return decision
    except BaseException as error:
        audit.update(status='FAIL', completed_outer_units=len(rows), error=repr(error),
                     traceback=traceback.format_exc(), CPU_seconds=time.process_time()-cpu,
                     wall_seconds=time.perf_counter()-started)
        write(OUT / f'independent_{phase}_audit.json', audit)
        write(OUT / f'{phase}_decision.json', dict(status='NOT_COMPLETE', phase=phase, selected=None,
              numerical_complete=False, completed=len(rows), expected=audit.get('expected_outer_units'), error=repr(error)))
        raise


def _costs():
    action_path = OUT / 'actions.jsonl'
    actions = ([json.loads(line) for line in action_path.read_text(encoding='utf-8').splitlines() if line.strip()]
               if action_path.exists() else [])
    processes = read(OUT / 'process_costs.json') if (OUT / 'process_costs.json').exists() else []
    ledger = read(OUT / 'call_ledger.json') if (OUT / 'call_ledger.json').exists() else {}
    plan = read(CFG / 'frozen_plan.json')
    receipt = (read(OUT / 'cpu_acceptance_accounting.json')
               if (OUT / 'cpu_acceptance_accounting.json').exists() else None)
    standalone = []
    for path in sorted((OUT / 'units').glob('*/*/*/*/complete.json')):
        data = read(path)
        rel = path.relative_to(OUT / 'units').parts
        logical = data['logical_cost']
        standalone.append(dict(phase=rel[0], task=rel[1], seed=int(rel[2]), arm=rel[3],
             recorded_procedure_seconds=logical['wall_seconds'],
             shared_P_B_seconds=logical.get('base_context_predict_seconds'),
             shared_P_B_included=logical.get('shared_P_B_included_once_for_standalone', False),
             cold_end_to_end_seconds=None, startup_allocation_seconds=None,
             feature_generation_allocation_seconds=None,
             scope=('context_predict_records' if rel[3] in ('T_B', 'P_B') else
                    'three_OOF_P_B_residual_fit_predict_shared_P_B' if rel[3] == 'RES_BX540' else
                    'three_fold_grid_selection_final_fit_predict_records')))
    pd.DataFrame(actions).to_csv(OUT / 'cost_physical_actions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(processes).to_csv(OUT / 'cost_processes.csv', index=False, encoding='utf-8-sig')
    standalone_df = pd.DataFrame(standalone)
    standalone_df.to_csv(OUT / 'cost_standalone_units.csv', index=False, encoding='utf-8-sig')
    ids = [item['id'] for item in actions]
    _require(len(ids) == len(set(ids)), 'physical_action_counted_twice')
    if actions:
        _require(ledger.get('action_count') == len(actions), 'physical_action_ledger_count')
        _close(ledger['model_wall_seconds'], sum(item['wall_seconds'] for item in actions),
               'physical_action_wall_accounting', atol=1e-6)
        _close(ledger['CPU_seconds'], sum(item['cpu_seconds'] for item in actions),
               'physical_action_CPU_accounting', atol=1e-6)
    gpu_actions = [item for item in actions if item['kind'] == 'gpu_context_predict']
    cpu_actions = [item for item in actions if item['kind'] in ('cpu_rank', 'cpu_ridge')]
    gpu_fields = ('charged_contexts', 'charged_predictions', 'charged_views')
    _require(all(all(key in item for key in gpu_fields) for item in gpu_actions), 'GPU_attempt_count_evidence')
    _require(all('charged_cpu_fits' in item for item in cpu_actions), 'CPU_attempt_count_evidence')
    synthetic_cpu = (receipt['local_completed_cpu_fits'] + receipt['remote_cpu_fits_attempted']
                     if receipt is not None else 0)
    counted = dict(contexts=sum(item['charged_contexts'] for item in gpu_actions),
                   predictions=sum(item['charged_predictions'] for item in gpu_actions),
                   views=sum(item['charged_views'] for item in gpu_actions),
                   cpu_fits=sum(item['charged_cpu_fits'] for item in cpu_actions)+synthetic_cpu)
    for key, value in counted.items():
        _require(value == ledger.get(key, 0), 'charged_action_ledger_' + key)
    _require(counted['views'] == 8*counted['predictions'], 'charged_view_multiplier')
    caps = dict(contexts=plan['limits']['contexts_attempted'], predictions=plan['limits']['predicts_attempted'],
                views=plan['limits']['views_charged'], cpu_fits=plan['cpu_fit_limit'])
    _require(all(counted[key] <= caps[key] for key in caps), 'cumulative_call_cap')
    for item in gpu_actions:
        folder = ROOT / item['folder']
        _require((folder / 'attempt.json').is_file(), str(folder) + ':attempt_evidence')
        saved = read(folder / 'cost.json')
        _require(saved['id'] == item['id'], str(folder) + ':physical_action_identity')
        _require(all(saved[key] == item[key] for key in gpu_fields), str(folder) + ':attempt_charges')
    dev = read(OUT / 'development_decision.json') if (OUT / 'development_decision.json').exists() else {}
    conf = read(OUT / 'confirmation_decision.json') if (OUT / 'confirmation_decision.json').exists() else {}
    selected = dev.get('selected')
    matrix_finished = dev.get('numerical_complete', False) and (selected is None or conf.get('numerical_complete', False))
    expected = None
    if matrix_finished:
        gpu = 2+90*5+(300*(5 if selected == 'RES_BX540' else 2) if selected else 0)
        cpu = 90*31+(300*(1 if selected == 'RES_BX540' else 10) if selected else 0)+synthetic_cpu
        expected = dict(contexts=gpu, predictions=gpu, views=8*gpu, cpu_fits=cpu)
        _require(counted == expected, 'complete_matrix_call_accounting')
    ratios = []
    if len(standalone_df):
        for (phase, task), group in standalone_df.groupby(['phase', 'task']):
            pivot = group.pivot(index='seed', columns='arm', values='recorded_procedure_seconds')
            for candidate in CANDIDATES:
                if candidate in pivot and 'P_B' in pivot:
                    valid = pivot[[candidate, 'P_B']].dropna()
                    ratios.append(dict(phase=phase, task=task, candidate=candidate, baseline='P_B',
                                       n=len(valid), median_recorded_ratio=float((valid[candidate]/valid.P_B).median()),
                                       median_candidate_seconds=float(valid[candidate].median()),
                                       median_baseline_seconds=float(valid.P_B.median()),
                                       complete_cold_ratio=None))
    pd.DataFrame(ratios).to_csv(OUT / 'cost_paired_recorded_ratios.csv', index=False, encoding='utf-8-sig')
    summary = dict(
        ledger=ledger, physical_action_count=len(actions), recorded_outer_procedures=len(standalone),
        call_accounting_status='PASS', counted_attempts=counted, expected_complete_matrix=expected,
        cumulative_caps=caps, synthetic_CPU_accounting=receipt,
        synthetic_cost_scope='local Windows CPU acceptance and frozen Linux CPU acceptance retained separately; no cross-hardware timing ratio',
        complete_child_process_wall_seconds=sum(item['wall_seconds'] for item in processes) if processes else None,
        physical_action_wall_seconds=sum(item['wall_seconds'] for item in actions) if actions else None,
        failed_action_wall_seconds=sum(item['wall_seconds'] for item in actions if item.get('status') != 'COMPLETE') if actions else None,
        completed_action_wall_seconds=sum(item['wall_seconds'] for item in actions if item.get('status') == 'COMPLETE') if actions else None,
        physical_action_CPU_seconds=sum(item['cpu_seconds'] for item in actions) if actions else None,
        process_CPU_seconds_sampled=sum(item.get('CPU_seconds_sampled', 0) for item in processes) if processes else None,
        full_process_CPU_seconds=None,
        peak_tree_RSS_bytes_sampled=max((item.get('peak_tree_RSS_bytes_sampled', 0) for item in processes), default=None),
        full_cold_deployment_seconds=None, per_arm_cold_cost_qualification='NOT_DETERMINABLE',
        accounting='child process wall includes startup/imports/stages/output/shutdown; action timings are nested decomposition, never added to process wall',
        standalone_scope='recorded procedure includes inner selection or OOF and shared P_B once for RES; startup and shared feature construction allocation remain null',
        historical_other_tasks='separate immutable accounts; this task does not refund or reset them',
        paired_ratios=ratios)
    write(OUT / 'cost_summary.json', summary)
    return summary


def _number(value, signed=False):
    if value is None or not np.isfinite(value):
        return '缺失'
    return f'{value:+.6f}' if signed else f'{value:.6f}'


def write_report(status, selected=None):
    """Write the report from existing audit/decision/cost records without model calls."""
    OUT.mkdir(parents=True, exist_ok=True)
    plan = read(CFG / 'frozen_plan.json')
    decisions = {phase: read(OUT / f'{phase}_decision.json') for phase in ('development', 'confirmation')
                 if (OUT / f'{phase}_decision.json').exists()}
    audits = {phase: read(OUT / f'independent_{phase}_audit.json') for phase in decisions
              if (OUT / f'independent_{phase}_audit.json').exists()}
    costs = _costs()
    if selected is None and (OUT / 'selected_candidate.json').exists():
        selected = read(OUT / 'selected_candidate.json')['candidate']
    development_complete = (decisions.get('development', {}).get('numerical_complete', False)
                            and audits.get('development', {}).get('status') == 'PASS')
    confirmation_needed = decisions.get('development', {}).get('selected') is not None
    confirmation_complete = (decisions.get('confirmation', {}).get('numerical_complete', False)
                             and audits.get('confirmation', {}).get('status') == 'PASS')
    complete = status == 'COMPLETE' and development_complete and (not confirmation_needed or confirmation_complete)
    final_status = 'DONE' if complete else 'NOT_COMPLETE'
    scientific = (decisions.get('confirmation', decisions.get('development', {})).get('status', 'NO_SCIENTIFIC_DECISION')
                  if complete else 'NOT_COMPLETE')
    lines = ['# 固定标签预算下的片段关系表示与排序比较', '',
             f'任务 {plan["task"]}。数值与交付状态 **{final_status}**，科学决定 **{scientific}**。', '',
             '比较限定于既有2004条D0与900条N。R100和379条S不参与训练、选参或评价。'
             '主比较为各候选相对同划分P_B，T_B作为第二对照。', '']
    if complete and selected is None:
        lines += ['四个候选的开发比较已完成，没有候选同时通过OLD收益与NEW/A_GROUP保护门槛，任务在开发后结题。', '']
    elif complete:
        result = decisions['confirmation']
        lines += [f'开发冻结的唯一候选为 **{selected}**。'
                  + ('其三项确认门槛全部通过，形成可继续研究的候选。' if result['status'] == 'PASS_INTERNAL_CONFIRMATION'
                     else '其确认门槛未全部通过，保留原P_B对照，不继续确认第二名。'), '']
    else:
        failure = read(OUT / 'failure.json') if (OUT / 'failure.json').exists() else {}
        lines += ['预定矩阵或独立复核尚未完整完成，当前记录不能作为完整负结果或晋级结论。', '',
                  f'停止记录：{failure.get("error", "参见阶段决定及独立审计记录")}。', '']
    lines += ['## 固定比较与选择规则', '',
              '| 流程 | 表示与目标 |', '| --- | --- |',
              '| T_B | TabICLv2＋P12原生回归 |', '| P_B | TabPFN-3.5 Base＋C12原生回归 |',
              '| R_B225 | 36主效应＋189个B内成对对比列，岭回归 |',
              '| R_BX540 | B225再加315个A×B成对对比列，岭回归 |',
              '| RANK_BX540 | BX540，均匀抽取最多16384个不等真值训练对，逻辑排序损失 |',
              '| RES_BX540 | 三折训练OOF的P_B残差，BX540岭回归，固定0.5收缩 |', '',
              '岭回归α为1、10、100，排序正则为0.001、0.01、0.1。'
              '三折仅在外训练集内选择，1e−12内并列选择更强正则。'
              'OLD内层只评分D0验证行，NEW/A_GROUP只评分N验证行；A_GROUP内层按A分组。', '',
              '开发OLD四项主比较采用98.75%配对区间，均值增加至少0.005且下界大于0。'
              'NEW及A_GROUP的95%区间下界均须不低于−0.01。'
              '开发只选唯一合格且OLD增益最高的候选，按固定候选顺序处理并列。'
              '确认使用三类任务各100个新划分，主比较95%区间，失败后不换第二名。', '']
    for phase, label in (('development', '开发'), ('confirmation', '确认')):
        path = OUT / f'{phase}_metrics.csv'
        if not path.exists():
            continue
        table = pd.read_csv(path)
        lines += [f'## {label}结果', '',
                  '| 任务 | 流程 | 划分数 | 平均Sp | top10召回 | best10 regret | MAE | RMSE |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for (task, arm), group in table.groupby(['task', 'arm'], sort=False):
            means = group[list(METRICS)].mean()
            lines.append(f'| {task} | {arm} | {len(group)} | ' + ' | '.join(_number(means[m]) for m in METRICS) + ' |')
        lines += ['', '| 任务 | 候选−对照 | Sp均值差 | 中位差 | 胜/平/负 | 配对区间 |',
                  '| --- | --- | ---: | ---: | --- | --- |']
        for item in decisions.get(phase, {}).get('comparisons', []):
            if item['metric'] != 'spearman':
                continue
            lines.append(f'| {item["task"]} | {item["candidate"]}−{item["baseline"]} | '
                         f'{_number(item["mean"], True)} | {_number(item["median"], True)} | '
                         f'{item["wins"]}/{item["ties"]}/{item["losses"]} | '
                         f'[{_number(item["low"])}, {_number(item["high"])}] |')
        decision = decisions.get(phase, {})
        lines += ['', f'外层结果完整度 {decision.get("completed", len(table))}/{decision.get("expected", "未登记")}。'
                  f'阶段决定 {decision.get("status", "NOT_COMPLETE")}。', '',
                  f'独立保存记录复核见 [independent_{phase}_audit.json](independent_{phase}_audit.json)，'
                  f'逐指标配对结果见 [{phase}_paired_results.csv]({phase}_paired_results.csv)。', '']
    lines += ['## 成本与独立复核', '',
              '物理动作账每项只计一次。RES独立流程成本包含共享P_B及三份OOF、残差拟合和预测；'
              '共享P_B在物理执行账不重复收费。网格流程包括全部内层选择与最终拟合，未只计最后一次预测。', '',
              f'完整子进程累计墙钟 {_number(costs["complete_child_process_wall_seconds"])} 秒，'
              f'动作级累计墙钟 {_number(costs["physical_action_wall_seconds"])} 秒。'
              '两者为父级与内部阶段，不相加。子进程CPU与RSS来自定时采样，完整CPU精确值仍缺失。', '',
              f'累计调用账为 `{json.dumps(costs["ledger"], ensure_ascii=False)}`。', '',
              '独立流程表保留本次实际记录的上下文、调参、OOF、拟合与预测成本。'
              '进程启动及共同特征构造的逐臂分摊未实测，保留null；完整冷部署资格不可判定。'
              '冷成本不以驻留预测或动作总时长替代，失败成本保留在物理账。', '',
              '| 阶段 | 任务 | 候选 | 配对数 | 候选过程秒中位数 | P_B过程秒中位数 | 逐划分比中位数 |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for item in costs['paired_ratios']:
        lines.append(f'| {item["phase"]} | {item["task"]} | {item["candidate"]} | {item["n"]} | '
                     f'{item["median_candidate_seconds"]:.3f} | {item["median_baseline_seconds"]:.3f} | '
                     f'{item["median_recorded_ratio"]:.3f} |')
    receipt = costs.get('synthetic_CPU_accounting')
    if receipt:
        lines += ['', f'本地Windows合成准备已执行{receipt["local_completed_cpu_fits"]}次CPU拟合，'
                  f'远端冻结Linux验收计入{receipt["remote_cpu_fits_attempted"]}次。'
                  f'本地测试主体记录{_number(receipt.get("local_test_body_seconds"))}秒，'
                  f'本地工具进程墙钟记录{_number(receipt.get("local_tool_wall_seconds"))}秒，二者包含关系不相加。'
                  '本地准备与远端子进程成本分列，不用跨环境比值证明加速。']
    lines += ['', '复核读取保存数组和参数，核对精确训练/测试ID、训练统计、类别集合、八视图均值、'
              'CPU系数重建、三折选参分数、OOF每行一次及残差合成。'
              '复核不建立模型、不新增拟合或预测。', '', '## 解释范围', '',
              '所有划分来自同一批固定标签，区间描述划分稳定性；不能把重复测试行视为独立新样本。'
              '本轮不新增盲外测。0.60是研究目标，统计门槛通过不等于已经达到0.60。'
              '模型对排序目标的改善也不直接证明真实选样效率或实验成本节省。', '',
              '科学配置与历史结果保持独立。此任务未授权最终全量模型拟合、替换活动数据或部署。', '',
              '## 交付文件', '',
              '- [实际动作账](cost_physical_actions.csv)、[完整子进程账](cost_processes.csv)。',
              '- [逐臂独立过程成本](cost_standalone_units.csv)、[同划分过程成本比](cost_paired_recorded_ratios.csv)。',
              '- [成本范围及缺失项](cost_summary.json)、[调用账](call_ledger.json)。',
              '- `units/`保存逐预测、训练统计、CPU系数、内层选择和OOF记录。',
              '- [交付状态](delivery_status.json)。', '']
    (OUT / '结果报告.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'README.md').write_text(
        '# 片段关系表示与排序比较\n\n'
        f'状态 {final_status}；科学决定 {scientific}。\n\n'
        '[中文结果报告](结果报告.md)汇总科学结果、独立复核与完整成本范围。\n\n'
        '`units/`包含保存预测及训练状态。`development_metrics.csv`与条件触发的'
        '`confirmation_metrics.csv`保留全部外层结果；对应paired_results、decision和independent审计文件可逐项追溯。\n\n'
        '共享物理执行与逐臂独立流程分账。完整冷部署及未实测分摊保留null，不能以过程比替代冷成本。\n',
        encoding='utf-8')
    delivery = dict(status=final_status, scientific_decision=scientific, selected=selected,
                    numerical_development_complete=development_complete,
                    confirmation_required=confirmation_needed,
                    numerical_confirmation_complete=confirmation_complete,
                    full_cold_cost_determinable=False, final_model_fitted=False,
                    new_review_fits=0, new_review_predictions=0,
                    created_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat())
    write(OUT / 'delivery_status.json', delivery)
    return delivery
