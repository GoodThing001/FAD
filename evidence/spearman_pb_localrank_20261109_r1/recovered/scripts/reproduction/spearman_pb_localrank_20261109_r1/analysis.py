"""Independent reconstruction of saved predictions, decisions and complete costs."""
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr
from sklearn.model_selection import train_test_split

from .protocol import ROOT, TAG, CFG, OUT, TASKS, ARMS, CANDIDATES, read, write
from scripts.reproduction.tabpfn35_record_validation_20261028.state_record import differences, classify_changes

METRICS = ('spearman', 'top10_recall', 'best10_regret', 'MAE', 'RMSE')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message, atol=1e-10, rtol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, atol=atol, rtol=rtol), message)


def arrays(path):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key].copy() for key in handle.files}


def snapshot(folder, name):
    with np.load(folder / (name + '.npz'), allow_pickle=True) as handle:
        def decode(value):
            if isinstance(value, dict) and 'array_key' in value:
                result = handle[value['array_key']].copy()
                require(list(result.shape) == value['shape'] and str(result.dtype) == value['dtype'], 'snapshot_array_schema')
                return result
            if isinstance(value, dict) and 'nonfinite_scalar' in value:
                return float(value['nonfinite_scalar'])
            if isinstance(value, dict):
                return {key: decode(part) for key, part in value.items()}
            if isinstance(value, list):
                return [decode(part) for part in value]
            return value
        return decode(read(folder / (name + '.json')))


def independent_target(y, arm):
    if arm != 'P_B_RANK':
        return y.copy(), None, None
    values, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    centers = (np.cumsum(counts) - counts / 2.) / len(y)
    return centers[inverse], centers, values


def independent_features(sequences, positions, arm):
    columns = [[sequence[position - 1] for position in positions] for sequence in sequences]
    if arm == 'P_B_B2':
        for row, sequence in zip(columns, sequences):
            row.extend(sequence[position - 1:position + 1] for position in range(133, 139))
    return np.asarray(columns, dtype=str)


def calculate_metrics(truth, score, original, ids):
    require(np.isfinite(truth).all() and np.isfinite(score).all() and np.isfinite(original).all(), 'metric_nonfinite')
    require(len(truth) > 1 and np.ptp(truth) > 0 and np.ptp(score) > 0, 'undefined_spearman')
    actual, predicted = np.lexsort((ids, truth)), np.lexsort((ids, score))
    k = math.ceil(len(truth) / 10)
    return dict(spearman=float(pearsonr(rankdata(truth), rankdata(score)).statistic),
                top10_recall=len(set(actual[:k]) & set(predicted[:k])) / k,
                best10_regret=float(truth[predicted[:10]].min() - truth.min()),
                MAE=float(np.mean(np.abs(original - truth))),
                RMSE=float(np.sqrt(np.mean((original - truth) ** 2))))


def audit_native(folder, target, width, expected_score, expected_views, gpu_baselines, audit):
    before, after = snapshot(folder, 'state_before'), snapshot(folder, 'state_after')
    changes = differences(before, after)
    events = read(folder / 'CPU_validation_events.json')
    dispatch = read(folder / 'GPU_training_prefix_provenance.json')
    verdict = classify_changes(before, after, changes, events, dispatch)
    recorded = snapshot(folder, 'state_differences')
    require(verdict['training_state_isolated'] and not verdict['unexplained_changes'], 'native_training_state_changed')
    require(not differences(verdict, recorded), 'state_difference_record_mismatch')
    require(len(dispatch) == 8 and all(row['training_prefix_matches_cached_X'] and not row['query_labels_passed']
            and row['num_train_rows'] == len(target) for row in dispatch), 'GPU_training_prefix')
    fits = snapshot(folder, 'GPU_training_fits')
    require(bool(fits), 'missing_GPU_training_statistics')
    for fit in fits:
        require(fit['rows'] == fit['expected_training_rows'] == len(target), 'GPU_fit_row_scope')
        key = (fit['member'], fit['step'])
        current = dict(input=fit['input'], fitted_statistics=fit['fitted_statistics'])
        if key not in gpu_baselines:
            gpu_baselines[key] = current
        require(not differences(gpu_baselines[key], current), 'GPU_statistics_changed_between_queries')
        require(not fit['differences_from_training_baseline'], 'GPU_recorded_statistic_difference')
    precision = read(folder / 'forward_precision_actual.json')
    require(precision['views'] == 8 and precision['queries'] == len(expected_score)
            and precision['training_state_isolated'] and precision['GPU_training_prefix_and_statistics_valid'], 'native_precision_contract')
    require(precision['parameter_dtypes'] == ['torch.float32'], 'native_parameter_dtype')
    require(bool(precision['observations']) and all(not item['grad_enabled'] and not item['autocast_enabled']
            and item['float_input_dtypes'] == ['torch.float32'] for item in precision['observations']), 'native_forward_precision')
    require(len(before['members']) == 8, 'native_member_count')
    for member in before['members']:
        require(len(member['X_train']) == len(target) and len(member['y_train']) == len(target), 'native_training_array_rows')
    values = arrays(folder / 'prediction.npz')
    require(values['view_means'].shape == (8, len(expected_score)), 'native_view_shape')
    close(values['prediction'], expected_score, 'native_saved_prediction', 1e-7, 1e-7)
    close(values['view_means'], expected_views, 'native_saved_view_means', 1e-7, 1e-7)
    close(values['view_means'].mean(axis=0), expected_score, 'native_view_mean', 1e-5, 1e-5)
    probabilities = values['mean_bucket_probabilities']
    close(probabilities.sum(axis=1), np.ones(len(expected_score)), 'native_probability_sum', 1e-5, 1e-5)
    require((probabilities >= 0).all(), 'native_negative_probability')
    close(probabilities @ values['bucket_means'], expected_score, 'native_distribution_mean', 1e-5, 1e-5)
    require(np.all(np.diff(values['raw_borders']) > 0), 'native_borders_order')
    audit['queries_reconstructed'] += 1
    audit['views_reconstructed'] += 8
    audit['training_state_comparisons'] += 1


def audit_unit(folder, spec, arm, frame, audit, synthetic=False):
    train = np.asarray(spec['train'], dtype=int)
    test = np.asarray(spec['test'], dtype=int)
    y = frame.gbsa.to_numpy(float)
    ids = frame.candidate_id.to_numpy(str)
    sequences = frame.Sequence.to_numpy(str)
    plan = read(CFG / 'frozen_plan.json')
    target, u_knots, y_knots = independent_target(y[train], arm)
    xtr = independent_features(sequences[train], plan['positions_1based'], arm)
    actual = read(folder / 'fitted_contract_actual.json')
    require(actual['categorical_indices'] == list(range(xtr.shape[1])) and actual['n_estimators'] == 8
            and actual['precision'] == 'torch.float32' and not actual['autocast']
            and actual['fit_mode'] == 'fit_preprocessors' and actual['tuning_config'] is None, 'fitted_native_contract')
    kwargs = actual['source']['kwargs']
    require(actual['source']['software_commit'] == plan['TabPFN']['software_commit']
            and actual['source']['version'] == plan['TabPFN']['package_version']
            and kwargs['random_state'] == 20261030 and kwargs['n_estimators'] == 8
            and kwargs['categorical_features_indices'] == list(range(xtr.shape[1])), 'source_and_constructor_contract')
    require(len(actual['categories']) == xtr.shape[1] and all(set(col) == set(xtr[:, j])
            for j, col in enumerate(actual['categories'])), 'training_only_category_dictionary')
    validated = arrays(folder / 'validated_training_y.npz')['y']
    close(validated, target.astype(validated.dtype), 'native_target_values', 0., 0.)
    close([actual['target_mean'], actual['target_scale']], [float(validated.mean()), float(validated.std()) + 1e-20],
          'native_training_target_statistics', 1e-12, 1e-12)
    inputs = arrays(folder / 'training_inputs.npz')
    require(np.array_equal(inputs['train'], train) and np.array_equal(inputs['train_ids'], ids[train])
            and np.array_equal(inputs['features'], xtr), 'saved_training_inputs')
    close(inputs['truth'], y[train], 'saved_training_truth', 0., 0.)
    close(inputs['target'], target, 'saved_training_target', 0., 0.)
    transform = read(folder / 'target_transform.json')
    require(not transform['query_labels_used'] and transform['training_rows'] == len(train), 'target_transform_scope')
    if arm == 'P_B_RANK':
        close(transform['inverse_gbsa_knots'], y_knots, 'inverse_y_knots', 0., 0.)
        close(transform['inverse_percentile_knots'], u_knots, 'inverse_rank_knots', 0., 0.)
    weight = read(folder / 'weight_no_update.json')
    require(weight['gradients_all_none'] and weight['optimizer_calls'] == 0
            and weight['sampled_parameter_values_unchanged'], 'weight_updates')
    require([{k:v for k,v in row.items() if k != 'version'} for row in weight['initial_after_load']]
            == [{k:v for k,v in row.items() if k != 'version'} for row in weight['final']], 'saved_parameter_samples')
    gpu_baselines = {}
    query_names = ('batch', 'single', 'changed') if synthetic else ('',)
    result = None
    scores = {}
    for name in query_names:
        query_folder = folder / name
        current_test = test[:1] if name == 'single' else test
        xquery = independent_features(sequences[current_test], plan['positions_1based'], arm)
        if name == 'changed':
            letters = np.asarray([list(s) for s in sequences[current_test]])
            positions = plan['positions_1based']
            symbols = 'ACGU'
            for row in letters:
                position = positions[6] - 1
                row[position] = symbols[(symbols.index(row[position]) + 1) % 4]
                row[positions[11] - 1] = 'U'
            changed_sequences = np.asarray([''.join(row) for row in letters])
            xquery = independent_features(changed_sequences, positions, arm)
        saved = arrays(query_folder / 'predictions.npz')
        require(np.array_equal(saved['train'], train) and np.array_equal(saved['test'], current_test)
                and np.array_equal(saved['test_ids'], ids[current_test]), 'exact_prediction_identity')
        require(np.array_equal(saved['train_features'], xtr) and np.array_equal(saved['query_features'], xquery), 'encoded_feature_values')
        close(saved['truth'], y[current_test], 'outer_truth', 0., 0.)
        close(saved['train_truth'], y[train], 'outer_training_truth', 0., 0.)
        close(saved['train_target'], target, 'outer_training_target', 0., 0.)
        score, views = saved['prediction'], saved['raw_views']
        require(score.shape == (len(current_test),) and views.shape == (8, len(current_test)), 'prediction_shapes')
        original = np.interp(score, u_knots, y_knots) if arm == 'P_B_RANK' else score
        close(saved['original_scale_prediction'], original, 'training_inverse_prediction', 1e-10, 1e-10)
        audit_native(query_folder / 'native', target, xtr.shape[1], score, views, gpu_baselines, audit)
        if len(current_test) > 1:
            metrics = calculate_metrics(y[current_test], score, original, ids[current_test])
            recorded_metrics = read(query_folder / 'query_cost.json')['metrics']
            close([recorded_metrics[k] for k in METRICS], [metrics[k] for k in METRICS], 'recorded_metrics')
            if not name or name == 'batch':
                result = metrics
        scores[name] = score
    complete = read(folder / 'complete.json')
    require(complete['model_seed'] == 20261030 and complete['arm'] == arm
            and complete['views'] == (24 if synthetic else 8), 'completed_unit_identity')
    close([complete['metrics'][k] for k in METRICS], [result[k] for k in METRICS], 'complete_metrics')
    if synthetic:
        acceptance = read(folder / 'synthetic_acceptance.json')
        require(acceptance['status'] == 'PASS' and acceptance['unseen_category_query_present'], 'synthetic_acceptance')
        close(acceptance['query_single_absolute_difference'], abs(scores['single'][0] - scores['batch'][0]), 'single_batch_difference')
    audit['contexts_reconstructed'] += 1
    return result


def load_frame(plan):
    d0 = pd.read_csv(ROOT / plan['inputs']['D0'], usecols=['candidate_id', 'Sequence', 'gbsa'])
    new = pd.read_csv(ROOT / plan['inputs']['N'], usecols=['candidate_id', 'Sequence', 'gbsa']).sort_values('candidate_id')
    frame = pd.concat([d0.assign(source='D0'), new.assign(source='N')], ignore_index=True)
    require(len(d0) == 2004 and len(new) == 900 and frame.candidate_id.is_unique and frame.Sequence.is_unique, 'input_identity')
    return frame


def analyze():
    started, cpu = time.perf_counter(), time.process_time()
    audit = dict(status='RUNNING', contexts_reconstructed=0, queries_reconstructed=0, views_reconstructed=0,
                 training_state_comparisons=0, new_fits=0, new_predictions=0, R_truth_read=False)
    rows = []
    try:
        plan = read(CFG / 'frozen_plan.json')
        frame = load_frame(plan)
        splits = read(CFG / 'splits.json')['development']
        rng = np.random.default_rng(plan['synthetic']['seed'])
        codes = rng.integers(0, 4, size=(3171, 12), dtype=np.uint8)
        codes[:2503, 11] %= 3
        codes[2503:, 11] = 3
        labels = -35 + np.sin(np.arange(len(codes)) * .17) + codes[:, 6] * .3
        scaffold = plan['reference']['reference_sequence']
        sequences = []
        for code in codes:
            letters = list(scaffold)
            for p, value in zip(plan['positions_1based'], code):
                letters[p - 1] = 'ACGU'[value]
            sequences.append(''.join(letters))
        synthetic_frame = pd.DataFrame(dict(candidate_id=[f'synthetic_{i:04d}' for i in range(3171)],
                                            Sequence=sequences, gbsa=labels))
        synthetic_spec = dict(train=list(range(2503)), test=list(range(2503, 3171)))
        for arm in ARMS:
            audit_unit(OUT / 'preflight' / arm, synthetic_spec, arm, synthetic_frame, audit, synthetic=True)
        groups = frame.Sequence.str.slice(114, 119).to_numpy()
        for task in TASKS:
            require(len(splits[task]) == 30, 'task_split_count')
            for spec in splits[task]:
                train, test = np.asarray(spec['train']), np.asarray(spec['test'])
                d0_index = np.flatnonzero(frame.source.to_numpy() == 'D0')
                n_index = np.flatnonzero(frame.source.to_numpy() == 'N')
                if task == 'OLD':
                    d0_index, expected_test = train_test_split(d0_index, test_size=.2, random_state=spec['seed'])
                    d0_index.sort()
                elif task == 'NEW':
                    n_index, expected_test = train_test_split(n_index, test_size=.2, random_state=spec['seed'])
                    n_index.sort()
                else:
                    unique_a = np.unique(groups[n_index])
                    held = np.random.default_rng(spec['seed']).choice(unique_a, math.ceil(.2 * len(unique_a)), replace=False)
                    expected_test = n_index[np.isin(groups[n_index], held)]
                    d0_index = d0_index[~np.isin(groups[d0_index], held)]
                    n_index = n_index[~np.isin(groups[n_index], held)]
                require(np.array_equal(test, expected_test) and np.array_equal(train, np.r_[d0_index, n_index]),
                        'independent_split_reconstruction')
                require(np.array_equal(train, spec['D0'] + spec['N']) and not np.intersect1d(train, test).size,
                        'outer_train_test_partition')
                require(len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test), 'duplicate_index')
                require(frame.iloc[test].source.eq('D0' if task == 'OLD' else 'N').all(), 'query_source')
                if task == 'OLD':
                    require(len(spec['D0']) == 1603 and len(spec['N']) == 900 and len(test) == 401, 'OLD_count')
                elif task == 'NEW':
                    require(len(spec['D0']) == 2004 and len(spec['N']) == 720 and len(test) == 180, 'NEW_count')
                else:
                    require(not set(groups[train]) & set(groups[test]), 'A_GROUP_overlap')
                for arm in ARMS:
                    folder = OUT / 'units/development' / task / str(spec['seed']) / arm
                    require((folder / 'complete.json').is_file(), 'missing_unit:' + str(folder))
                    result = audit_unit(folder, spec, arm, frame, audit)
                    rows.append(dict(task=task, seed=spec['seed'], arm=arm, train_rows=len(train), query_rows=len(test), **result))
        metrics = pd.DataFrame(rows)
        require(len(metrics) == 270, 'development_matrix_count')
        metrics.to_csv(OUT / 'development_metrics.csv', index=False, encoding='utf-8-sig')
        rng = np.random.default_rng(plan['statistical_seed'])
        comparisons = []
        for task in TASKS:
            seeds = [s['seed'] for s in splits[task]]
            index = rng.integers(0, 30, size=(plan['bootstrap_draws'], 30))
            table = metrics[metrics.task.eq(task)].set_index(['seed', 'arm'])
            for candidate in CANDIDATES:
                for metric in METRICS:
                    a = np.asarray([table.loc[(seed, candidate), metric] for seed in seeds])
                    b = np.asarray([table.loc[(seed, 'P_B'), metric] for seed in seeds])
                    delta = a - b
                    tail = plan['development_tail'] if task == 'OLD' and metric == 'spearman' else plan['protection_tail']
                    lo, hi = np.quantile(delta[index].mean(axis=1), [tail, 1 - tail])
                    comparisons.append(dict(task=task, candidate=candidate, baseline='P_B', metric=metric,
                        n=30, mean=float(delta.mean()), median=float(np.median(delta)), low=float(lo), high=float(hi),
                        wins=int((delta > 1e-12).sum()) if metric not in ('MAE','RMSE','best10_regret') else int((delta < -1e-12).sum()),
                        ties=int((abs(delta) <= 1e-12).sum()),
                        losses=int((delta < -1e-12).sum()) if metric not in ('MAE','RMSE','best10_regret') else int((delta > 1e-12).sum()),
                        tail=tail, interval='fixed_table_split_randomness', positive_means_better=metric not in ('MAE','RMSE','best10_regret')))
        paired = pd.DataFrame(comparisons)
        for name in ('paired_results.csv', 'development_paired_results.csv'):
            paired.to_csv(OUT / name, index=False, encoding='utf-8-sig')
        eligibility = []
        for candidate in CANDIDATES:
            comparison = {t: next(v for v in comparisons if v['task'] == t and v['candidate'] == candidate and v['metric'] == 'spearman') for t in TASKS}
            gates = dict(OLD_mean=comparison['OLD']['mean'] >= plan['min_old_delta'], OLD_interval=comparison['OLD']['low'] > 0,
                         NEW=comparison['NEW']['low'] >= plan['protect_delta'], A_GROUP=comparison['A_GROUP']['low'] >= plan['protect_delta'])
            eligibility.append(dict(candidate=candidate, eligible=all(gates.values()), gates=gates, comparisons=comparison))
        decision = dict(status='COMPLETE_ELIGIBLE_FOR_SEPARATE_CONFIRMATION' if any(v['eligible'] for v in eligibility) else 'COMPLETE_NO_ELIGIBLE_CANDIDATE',
                        numerical_complete=True, expected=270, completed=270, eligibility=eligibility,
                        confirmation_started=False, final_model_fit=False, deployment=False)
        for name in ('decision.json', 'development_decision.json'):
            write(OUT / name, decision)
        cost_summary(complete=True)
        audit.update(status='PASS', expected_outer_units=270, completed_outer_units=270, scientific_decision=decision['status'],
                     wall_seconds=time.perf_counter() - started, CPU_seconds=time.process_time() - cpu)
        require(audit['contexts_reconstructed'] == 273 and audit['queries_reconstructed'] == 279 and audit['views_reconstructed'] == 2232,
                'independent_complete_matrix')
        for name in ('audit.json', 'independent_development_audit.json'):
            write(OUT / name, audit)
        write(OUT / 'bootstrap_specification.json', dict(seed=plan['statistical_seed'], draws=20000, unit='paired_split',
              task_order=TASKS, shared_indices_within_task=True, primary_tail=.0125, protection_tail=.025,
              scope='same fixed labels; no independent external validation'))
        return decision
    except BaseException as error:
        audit.update(status='FAIL', completed_outer_units=len(rows), error=repr(error), traceback=traceback.format_exc(),
                     wall_seconds=time.perf_counter() - started, CPU_seconds=time.process_time() - cpu)
        for name in ('audit.json', 'independent_development_audit.json'):
            write(OUT / name, audit)
        raise


def cost_summary(complete=False):
    actions_path = OUT / 'actions.jsonl'
    actions = [json.loads(v) for v in actions_path.read_text(encoding='utf-8').splitlines() if v.strip()] if actions_path.exists() else []
    processes = read(OUT / 'process_costs.json') if (OUT / 'process_costs.json').exists() else []
    ledger = read(OUT / 'call_ledger.json') if (OUT / 'call_ledger.json').exists() else {}
    attempts = {key: sum(item.get(field, 0) for item in actions) for key, field in
                [('contexts','charged_contexts'), ('predictions','charged_predictions'), ('views','charged_views')]}
    require(len({v['id'] for v in actions}) == len(actions) == ledger.get('action_count', 0), 'unique_action_count')
    for key, value in attempts.items():
        require(value == ledger.get(key, 0), 'action_attempt_ledger:' + key)
    if actions:
        close(sum(v['wall_seconds'] for v in actions), ledger['model_wall_seconds'], 'action_wall_total', 1e-6)
        close(sum(v['cpu_seconds'] for v in actions), ledger['CPU_seconds'], 'action_CPU_total', 1e-6)
    if complete:
        require(attempts == dict(contexts=273, predictions=279, views=2232), 'complete_attempt_budget')
        require(all(v['status'] == 'COMPLETE' for v in actions), 'failed_action_in_complete_run')
        require(ledger['contexts_completed'] == 273 and ledger['predictions_completed'] == 279 and ledger['views_completed'] == 2232,
                'completed_call_ledger')
    units = []
    for action in actions:
        if action.get('kind') != 'development_context':
            continue
        saved = read(ROOT / action['folder'] / 'cost.json')
        require(saved == action, 'physical_action_saved_cost')
        units.append({key: action.get(key) for key in ('task','seed','arm','wall_seconds','encoding_seconds','target_transform_seconds',
              'context_seconds','weight_initialize_seconds','input_and_dataset_preprocessing_seconds','predict_seconds',
              'prediction_record_total_seconds','save_seconds','verification_seconds','cleanup_seconds','cpu_seconds','cuda_seconds')}
                     | dict(cold_end_to_end_seconds=None, process_startup_allocation_seconds=None, scope='encoding_target_fit_predict_records_cleanup'))
    pd.DataFrame(actions).to_csv(OUT / 'cost_physical_actions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(processes).to_csv(OUT / 'cost_processes.csv', index=False, encoding='utf-8-sig')
    unit_table = pd.DataFrame(units)
    unit_table.to_csv(OUT / 'cost_standalone_units.csv', index=False, encoding='utf-8-sig')
    ratios = []
    if len(unit_table):
        for task, group in unit_table.groupby('task'):
            pivot = group.pivot(index='seed', columns='arm', values='wall_seconds')
            for candidate in CANDIDATES:
                if candidate in pivot and 'P_B' in pivot:
                    valid = pivot[[candidate, 'P_B']].dropna()
                    ratios.append(dict(task=task, candidate=candidate, baseline='P_B', n=len(valid),
                        median_candidate_seconds=float(valid[candidate].median()), median_baseline_seconds=float(valid.P_B.median()),
                        median_recorded_ratio=float((valid[candidate] / valid.P_B).median()), full_cold_ratio=None))
    pd.DataFrame(ratios).to_csv(OUT / 'cost_paired_recorded_ratios.csv', index=False, encoding='utf-8-sig')
    result = dict(call_accounting_status='PASS', ledger=ledger, counted_attempts=attempts,
                  physical_action_count=len(actions), formal_units=len(units),
                  child_process_wall_seconds=sum(v['wall_seconds'] for v in processes) if processes else None,
                  physical_action_wall_seconds=sum(v['wall_seconds'] for v in actions) if actions else None,
                  physical_action_CPU_seconds=sum(v['cpu_seconds'] for v in actions) if actions else None,
                  failed_action_wall_seconds=sum(v['wall_seconds'] for v in actions if v['status'] != 'COMPLETE') if actions else None,
                  completed_action_wall_seconds=sum(v['wall_seconds'] for v in actions if v['status'] == 'COMPLETE') if actions else None,
                  process_CPU_seconds_sampled=sum(v.get('CPU_seconds_sampled', 0) for v in processes) if processes else None,
                  full_process_CPU_seconds=None,
                  peak_tree_RSS_bytes_sampled=max((v.get('peak_tree_RSS_bytes_sampled', 0) for v in processes), default=None),
                  full_cold_deployment_seconds=None, cold_cost_qualification='NOT_DETERMINABLE', paired_ratios=ratios,
                  accounting='Parent processes contain internal action stages; do not add them. CUDA and CPU are separate clocks.',
                  historical_costs='Prior tasks retain independent immutable accounts; not charged again to this run.',
                  preparation_and_recovery='Local preparation and archive recovery are separate from GPU model execution.')
    local_cpu = ROOT / 'evidence' / TAG / 'local_cpu_acceptance.json'
    result['local_CPU_acceptance'] = read(local_cpu) if local_cpu.exists() else None
    write(OUT / 'cost_summary.json', result)
    return result


def write_report(status='COMPLETE', decision=None):
    OUT.mkdir(parents=True, exist_ok=True)
    decision = decision or (read(OUT / 'development_decision.json') if (OUT / 'development_decision.json').exists() else {})
    costs = cost_summary(complete=status == 'COMPLETE')
    audit = read(OUT / 'independent_development_audit.json') if (OUT / 'independent_development_audit.json').exists() else {}
    lines = ['# P_B紧凑B片段关系与训练内秩目标比较', '', f'任务 `{TAG}`。数值状态 **{status}**，科学决定 **{decision.get("status", "NOT_COMPLETE")}**。', '',
             '本轮只使用D0的2004条和N的900条现有标签，三臂共享OLD、NEW和A_GROUP各30个精确划分。P_B维持原生C12；P_B_B2添加六列位置固定的相邻B二碱基类别；P_B_RANK用当前训练标签的百分位平均秩建立同配置上下文。模型权重、8视图、FP32及模型种子20261030保持固定。', '']
    if status == 'COMPLETE':
        require(audit.get('status') == 'PASS' and decision.get('numerical_complete'), 'report_complete_requires_audit')
        table = pd.read_csv(OUT / 'development_metrics.csv')
        lines += ['## 主要结果', '', '| 流程 | OLD Sp | NEW Sp | A_GROUP Sp |', '| --- | ---: | ---: | ---: |']
        for arm in ARMS:
            values = [table.loc[table.arm.eq(arm) & table.task.eq(task), 'spearman'].mean() for task in TASKS]
            lines.append('| ' + arm + ' | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |')
        lines += ['', '| 候选 | OLD平均增量 | 97.5%配对区间 | 胜/平/负 | 开发资格 |', '| --- | ---: | --- | --- | --- |']
        for item in decision['eligibility']:
            value = item['comparisons']['OLD']
            lines.append(f'| {item["candidate"]} | {value["mean"]:+.6f} | [{value["low"]:+.6f}, {value["high"]:+.6f}] | {value["wins"]}/{value["ties"]}/{value["losses"]} | {"通过" if item["eligible"] else "未通过"} |')
        lines += ['', '| 候选 | NEW Sp增量及95%区间 | A_GROUP Sp增量及95%区间 |', '| --- | --- | --- |']
        for item in decision['eligibility']:
            values = [item['comparisons'][task] for task in ('NEW', 'A_GROUP')]
            lines.append('| ' + item['candidate'] + ' | ' + ' | '.join(f'{v["mean"]:+.6f} [{v["low"]:+.6f}, {v["high"]:+.6f}]' for v in values) + ' |')
        lines += ['', '开发资格同时要求OLD平均增量至少0.005且97.5%区间下界大于0，NEW和A_GROUP的95%区间下界均不低于−0.01。资格只适用于本轮开发，不构成新外部验证或部署结论。', '',
                  'P_B_RANK的主要排序指标使用原生百分位尺度预测。MAE与RMSE使用训练内逆插值恢复的原单位预测；它们单列为校准后的误差，不能把原生秩分数当作GBSA值。', '',
                  '## 独立复核', '',
                  f'270份正式预测及9份合成查询记录已复算，检查{audit["contexts_reconstructed"]}份上下文、{audit["views_reconstructed"]}个视图、精确ID和划分、类别字典、训练目标与逆映射、CPU/GPU训练统计及预测聚合。全部配对区间由保存结果重算。状态PASS，复核新增拟合和预测均为0。', '']
    else:
        lines += ['矩阵或必要验收未完整通过，状态为NOT_COMPLETE。已完成记录及全部失败消耗保留，不能以未晋级代替未完成。', '']
    lines += ['## 实际成本', '', '| 任务 | 候选 | 已记录过程秒中位数 | 相对P_B配对成本比中位数 |', '| --- | --- | ---: | ---: |']
    for value in costs['paired_ratios']:
        lines.append(f'| {value["task"]} | {value["candidate"]} | {value["median_candidate_seconds"]:.3f} | {value["median_recorded_ratio"]:.3f} |')
    counts = costs['counted_attempts']
    lines += ['', f'累计上下文尝试{counts["contexts"]}/273，预测尝试{counts["predictions"]}/279，计费视图{counts["views"]}/2232。物理动作记录{costs["physical_action_count"]}条。', '',
              f'模型和CPU验收子进程累计墙钟：{costs["child_process_wall_seconds"]}秒；动作内层墙钟：{costs["physical_action_wall_seconds"]}秒。父级与内部阶段不相加。复核耗时：{audit.get("wall_seconds")}秒，CPU时间{audit.get("CPU_seconds")}秒。', '',
              '原生权重初始化、输入编码、目标变换、全部上下文与预测、记录和清理纳入动作账；进程启动及导入包含在子进程总墙钟。完整冷部署及逐臂启动分摊未测量，保持null，不能以表内过程比值判定完整冷成本。失败成本和完成成本分列，历史任务原账独立保留。', '',
              '## 证据与范围', '',
              '- [逐划分指标](development_metrics.csv)及[完整配对比较](paired_results.csv)。',
              '- [独立复核](independent_development_audit.json)及[阶段决定](development_decision.json)。',
              '- [物理账](cost_physical_actions.csv)、[完整子进程账](cost_processes.csv)、[各臂过程账](cost_standalone_units.csv)及[成本范围](cost_summary.json)。',
              '- [冻结配置](../../configs/experiments/' + TAG + '/frozen_plan.json)及[精确划分](../../configs/experiments/' + TAG + '/splits.json)。', '',
              '区间反映固定标签表的划分随机性，不是新外部盲测。没有读取R100真值、追加测量、确认实验、全量拟合或部署。完整原包回收状态以本地交付回执为准。', '']
    (OUT / '结果报告.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'README.md').write_text('# P_B三臂开发比较\n\n[中文结果报告](结果报告.md)\n\n'
        + f'状态：{status}。决定：{decision.get("status", "NOT_COMPLETE")}。\n\n'
        + '完整270份正式结果位于units/development/；合成记录位于preflight/；调用账、成本和独立复核保留原始记录。\n', encoding='utf-8')
    write(OUT / 'delivery_status.json', dict(status=status, numerical_complete=decision.get('numerical_complete', False),
          scientific_decision=decision.get('status'), independent_audit=audit.get('status'), model_calls_added_by_audit=0,
          archive_recovery='separate local receipt', report='结果报告.md', full_cold_cost='NOT_DETERMINABLE'))


if __name__ == '__main__':
    decision = analyze()
    write_report('COMPLETE', decision)
