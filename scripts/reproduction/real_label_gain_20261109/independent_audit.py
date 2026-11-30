"""Direct CPU reconstruction of training identities, predictions and evaluation."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TAG = 'real_label_gain_20261109'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def codes(records):
    return np.array([['ACGU'.index(r['Sequence'][p - 1]) for p in POSITIONS] for r in records], dtype=np.uint8)


def code_text(row):
    return ''.join(row['Sequence'][p - 1] for p in POSITIONS)


class Audit:
    def __init__(self):
        self.checks = {}
        self.plan = read(CFG / 'frozen_plan.json')
        self.groups = {k: rows(ROOT / p) for k, p in self.plan['inputs'].items()}
        self.splits = read(CFG / 'shared_splits.json')
        self.predictions = {}
        self.R_truth_read = False

    def check(self, name, condition):
        self.checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    def inputs(self):
        self.check('group_sizes', {k: len(v) for k, v in self.groups.items()} == {'D0': 2004, 'N': 900, 'S': 379, 'R': 100})
        for group, source in self.plan['input_sources'].items():
            self.check(group + '_exact_source', sorted(self.groups[group], key=lambda r: r['candidate_id']) ==
                       sorted(rows(ROOT / source), key=lambda r: r['candidate_id']))
        active = read(ROOT / 'data/active_dataset.json')
        registry = next(r for r in rows(ROOT / 'data/registry.csv') if r['dataset_id'] == 'fad_latest_20261021')
        self.check('D0_registered_identity', active['dataset_id'] == 'fad_latest_20261021' and
                   hashlib.sha256((ROOT / active['path']).read_bytes()).hexdigest().upper() == active['sha256'].upper() == registry['sha256'].upper())
        all_rows = [r for group in self.groups.values() for r in group]
        self.check('all_ids_unique', len({r['candidate_id'] for r in all_rows}) == 3383)
        self.check('all_sequences_unique', len({r['Sequence'] for r in all_rows}) == 3383)
        reference = read(ROOT / 'data/latest_20261021/reference.json')['reference_sequence']
        self.check('length_alphabet_scaffold', all(len(r['Sequence']) == 149 and set(r['Sequence']) <= set('ACGU') and
                   all(a == b for i, (a, b) in enumerate(zip(r['Sequence'], reference), 1) if i not in POSITIONS) for r in all_rows))
        self.check('R_has_identity_only', all(set(r) == {'candidate_id', 'Sequence', 'code'} for r in self.groups['R']))
        original_r = read(ROOT / 'reports/one_shot_1000_predict_gain_v2_20261031/main/R100_frozen.json')['rows']
        self.check('R_original_frozen_identity', {r['candidate_id']: r['Sequence'] for r in self.groups['R']} ==
                   {r['candidate_id']: r['sequence'] for r in original_r})
        self.check('R_codes_exact', all(r['code'] == code_text(r) for r in self.groups['R']))
        self.check('no_R_in_training_groups', not {r['candidate_id'] for r in self.groups['R']}.intersection(
                   r['candidate_id'] for k in ('D0', 'N', 'S') for r in self.groups[k]))
        self.check('finite_training_labels', all(math.isfinite(float(r['gbsa'])) for k in ('D0', 'N', 'S') for r in self.groups[k]))
        self.check('missing_supplement_dock_retained', all(r['dock'] == '' for r in self.groups['S']))
        self.check('split_count_and_unique_seeds', len(self.splits) == len({s['seed'] for s in self.splits}) == 30)
        expected = {r['candidate_id'] for r in self.groups['N']}
        for spec in self.splits:
            train, val = set(spec['train_ids']), set(spec['val_ids'])
            self.check(f'split_{spec["seed"]}', len(train) == len(spec['train_ids']) == 720 and
                       len(val) == len(spec['val_ids']) == 180 and not train & val and train | val == expected)
        self.check('fixed_numeric_recipe', self.plan['model_seed'] == 20261030 and self.plan['n_views'] == 8)
        self.check('unchanged_v2_scorer', read(CFG / 'scorer.json') == read(ROOT / 'configs/experiments/one_shot_1000_predict_gain_v2_20261031/scorer.json'))
        self.check('finite_attempt_budget', self.plan['limits']['model_loads_attempted'] == 1 and
                   self.plan['limits']['contexts_attempted'] == self.plan['limits']['predicts_attempted'] == 93 and
                   self.plan['limits']['views_charged'] == 744 and self.plan['automatic_retry'] is False)

    def inspect_context(self, folder, train, query):
        prefix = folder.relative_to(OUT).as_posix()
        expected = sorted(train, key=lambda r: r['candidate_id'])
        query = sorted(query, key=code_text)
        context = folder / 'context'
        with np.load(context / 'inputs.npz') as z:
            ids = z['candidate_id'].astype(str).tolist()
            self.check(prefix + '/training_ids', ids == [r['candidate_id'] for r in expected])
            self.check(prefix + '/training_codes', np.array_equal(z['codes'], codes(expected)))
            truth = np.array([float(r['gbsa']) for r in expected])
            self.check(prefix + '/training_values', np.array_equal(z['labels'], truth))
        self.check(prefix + '/query_training_disjoint', not set(ids).intersection(r['candidate_id'] for r in query))
        meta = read(context / 'context.json')
        self.check(prefix + '/context_recipe', meta['seed'] == 20261030 and meta['rows'] == len(expected) and
                   meta['native_input_width'] == 48 and meta['optimizer_calls'] == 0 and meta['training_order'] == 'candidate_id')
        with np.load(context / 'statistics.npz') as z:
            cast = truth.astype(np.float32).astype(np.float64)
            self.check(prefix + '/train_only_target_scaler', np.allclose(z['mean'], [cast.mean()], atol=1e-12, rtol=1e-12) and
                       np.allclose(z['scale'], [cast.std() or 1.], atol=1e-12, rtol=1e-12))
        blocks = list(context.glob('*/[0-9][0-9][0-9][0-9].npz'))
        self.check(prefix + '/one_query_block', len(blocks) == 1)
        block = blocks[0]
        with np.load(block) as z:
            qids = z['candidate_id'].astype(str).tolist()
            pred = z['prediction'].astype(float)
            raw = z['raw_views']
            self.check(prefix + '/ordered_query_identity', qids == [r['candidate_id'] for r in query] and np.array_equal(z['codes'], codes(query)))
            self.check(prefix + '/eight_finite_native_views', raw.shape == (8, len(query)) and np.isfinite(raw).all() and np.isfinite(pred).all())
            self.check(prefix + '/native_mean', np.allclose(raw.mean(axis=0), pred, atol=1e-5, rtol=1e-5))
        output = rows(folder / 'predictions.csv')
        self.check(prefix + '/prediction_export_identity', [r['candidate_id'] for r in output] == qids and
                   [r['sequence'] for r in output] == [r['Sequence'] for r in query])
        exported = np.array([float(r['pred_gbsa']) for r in output])
        self.check(prefix + '/prediction_export_exact', np.array_equal(pred, exported))
        cost = read(block.with_name(block.stem + '_cost.json'))
        obs = cost['observations']
        self.check(prefix + '/FP32_no_grad_no_amp', sum(x['batch'] for x in obs) == 8 and
                   all(x['dtype'] == 'torch.float32' and x['grad'] is False and x['amp'] is False for x in obs))
        self.check(prefix + '/query_cost_count', cost['rows'] == len(query) and cost['views'] == 8)
        self.predictions[prefix] = (qids, exported)

    def predictions_before_reveal(self):
        self.inputs()
        nonr = {r['candidate_id']: r for r in self.groups['N']}
        for spec in self.splits:
            selected = [nonr[k] for k in spec['train_ids']]
            query = [nonr[k] for k in spec['val_ids']]
            expected_truth = [{'candidate_id': r['candidate_id'], 'sequence': r['Sequence'], 'gbsa': r['gbsa']} for r in sorted(query, key=code_text)]
            self.check(f'internal/{spec["seed"]}/heldout_truth', rows(OUT / 'internal' / str(spec['seed']) / 'validation_truth.csv') == expected_truth)
            for arm, training in [('A', self.groups['D0']), ('B', self.groups['D0'] + selected),
                                  ('C', self.groups['D0'] + selected + self.groups['S'])]:
                self.inspect_context(OUT / 'internal' / str(spec['seed']) / arm, training, query)
        for arm, training in [('A', self.groups['D0']), ('B', self.groups['D0'] + self.groups['N']),
                              ('C', self.groups['D0'] + self.groups['N'] + self.groups['S'])]:
            self.inspect_context(OUT / 'final' / arm, training, self.groups['R'])
        ledger = read(OUT / 'call_ledger.json')
        self.check('actual_exact_call_ledger', all(ledger[k] == v for k, v in {
            'model_loads_attempted': 1, 'model_loads_completed': 1, 'contexts_attempted': 93, 'contexts_completed': 93,
            'predicts_attempted': 93, 'predicts_returned': 93, 'predicts_completed': 93, 'views_charged': 744, 'views_completed': 744}.items()))
        freeze = read(OUT / 'final/frozen_three_arms.json')
        scorer = read(CFG / 'scorer.json')
        self.check('three_arm_freeze_recipe', freeze['status'] == 'FROZEN' and freeze['seed'] == 20261030 and freeze['scorer_identity'] == scorer)
        self.check('three_arm_freeze_query', freeze['query_contract'] == {
            'query_set': 'R100_only', 'ordering': 'ACGU_12_code', 'max_batch_rows': 256,
            'candidate_ids': [r['candidate_id'] for r in sorted(self.groups['R'], key=code_text)]})
        self.check('exactly_three_frozen_arms', set(freeze['arms']) == {'A', 'B', 'C'})
        for arm, train in [('A', self.groups['D0']), ('B', self.groups['D0'] + self.groups['N']),
                           ('C', self.groups['D0'] + self.groups['N'] + self.groups['S'])]:
            record = freeze['arms'][arm]
            expected = sorted(train, key=lambda r: r['candidate_id'])
            self.check('frozen_' + arm + '_training', record['training_rows'] == expected and
                       record['training_candidate_ids'] == [r['candidate_id'] for r in expected])
            ids, pred = self.predictions['final/' + arm]
            source = {r['candidate_id']: r for r in self.groups['R']}
            expected_predictions = [{'candidate_id': key, 'sequence': source[key]['Sequence'], 'pred_gbsa': float(value)} for key, value in zip(ids, pred)]
            self.check('frozen_' + arm + '_predictions', record['predictions'] == expected_predictions)
            self.check('frozen_' + arm + '_paths', record['prediction_file'] == f'reports/{TAG}/final/{arm}/predictions.csv' and
                       record['context_file'] == f'reports/{TAG}/final/{arm}/context/context.json')
        runtime = read(OUT / 'prediction_runtime.json')
        self.check('actual_model_identity', runtime['version'] == '2.2.0' and runtime['packages'] == scorer['TabICL']['numeric_environment'] and
                   runtime['weight_sha256'] == scorer['TabICL']['weight_sha256'] and runtime['source_commit'] == scorer['TabICL']['source_commit'])
        self.check('actual_5090_FP32', '5090' in runtime['GPU_name'] and runtime['numeric_dtype'] == 'float32')
        self.check('GPU_headroom_observed', 2 <= runtime['GPU_limit_GiB'] <= runtime['GPU_free_at_admission_GiB'] - 2)
        unchanged = read(OUT / 'prediction_weight_no_update.json')
        self.check('no_parameter_updates', unchanged == {'parameter_versions_unchanged': True, 'gradients_all_none': True, 'optimizer_calls': 0})
        cost = read(OUT / 'process_costs.json')
        self.check('process_budget_and_cost', 0 <= cost['wall_seconds'] <= self.plan['model_process_wall_seconds'] and
                   cost['CPU_seconds'] >= 0 and cost['ledger'] == ledger)
        done = read(ROOT / 'runs' / TAG / 'DONE')
        self.check('standard_runner_accepted', done['return_code'] == 0 and done['acceptance_ok'] is True and done['terminal_state_ok'] is True)
        completed = read(OUT / 'execution_complete.json')
        self.check('supervisor_completed_without_retry', completed['automatic_retry'] is False and completed['prediction_return_code'] == 0)
        self.check('no_model_failure', not (OUT / 'FAILED.json').exists())

    def post_reveal(self):
        from scipy.stats import pearsonr, rankdata

        def metric(y, p):
            return {'spearman': float(pearsonr(rankdata(y), rankdata(p)).statistic),
                    'mae': float(np.mean(np.abs(y - p))),
                    'rmse': float(np.sqrt(np.mean((y - p) ** 2)))}

        release_receipt = read(ROOT / 'runs/one_shot_1000_predict_gain_v2_20261031/checkpoints/label_returns_v2/R_revealed.json')
        release_path = OUT / 'R100_revealed.csv'
        self.check('controlled_R_release', release_receipt['status'] == 'R100_REVEALED_FOR_FIXED_EVALUATION' and
                   Path(release_receipt['output']).resolve() == release_path.resolve())
        frozen_time = datetime.fromisoformat(read(OUT / 'final/frozen_three_arms.json')['frozen_at'].replace('Z', '+00:00'))
        released_time = datetime.fromisoformat(release_receipt['revealed_at'].replace('Z', '+00:00'))
        self.check('three_arms_frozen_before_reveal', frozen_time < released_time)
        released = rows(release_path)
        self.R_truth_read = True
        by_id = {r['candidate_id']: r for r in self.groups['R']}
        self.check('released_R_identity_exact', len(released) == len({r['candidate_id'] for r in released}) == 100 and
                   {r['candidate_id']: r['sequence'] for r in released} == {key: r['Sequence'] for key, r in by_id.items()})
        valid = [r for r in released if r['measurement_status'] == 'pass' and r['QC'] == 'pass' and math.isfinite(float(r['gbsa']))]
        self.check('enough_valid_R', len(valid) >= 3)
        ids = [r['candidate_id'] for r in valid]
        truth = np.array([float(r['gbsa']) for r in valid])
        summary = read(OUT / 'R_summary.json')
        point = {}
        model_predictions = {}
        for arm in ('A', 'B', 'C'):
            keys, values = self.predictions['final/' + arm]
            pred_by_id = dict(zip(keys, values))
            pred = np.array([pred_by_id[key] for key in ids])
            model_predictions[arm] = pred
            point[arm] = metric(truth, pred)
            for key, value in point[arm].items():
                self.check('R_' + arm + '_' + key, math.isclose(value, summary['arms'][arm][key], rel_tol=1e-10, abs_tol=1e-10))
        rng = np.random.Generator(np.random.PCG64(2026103005))
        draws = rng.integers(0, len(ids), size=(10000, len(ids)))
        sampled_y = truth[draws]
        ry = rankdata(sampled_y, axis=1)
        ry -= ry.mean(axis=1, keepdims=True)
        boot = {}
        for arm in ('A', 'B', 'C'):
            sampled_p = model_predictions[arm][draws]
            rp = rankdata(sampled_p, axis=1)
            rp -= rp.mean(axis=1, keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                correlations = np.sum(ry * rp, axis=1) / np.sqrt(np.sum(ry ** 2, axis=1) * np.sum(rp ** 2, axis=1))
            boot[arm] = {'spearman': correlations,
                         'mae': np.mean(np.abs(sampled_y - sampled_p), axis=1),
                         'rmse': np.sqrt(np.mean((sampled_y - sampled_p) ** 2, axis=1))}
        finite = np.logical_and.reduce([np.isfinite(boot[arm]['spearman']) for arm in ('A', 'B', 'C')])
        valid_count = int(finite.sum())
        self.check('paired_bootstrap_contract', summary['bootstrap']['draws'] == 10000 and summary['bootstrap']['seed'] == 2026103005 and
                   summary['bootstrap']['valid_draws'] == valid_count and summary['bootstrap']['minimum_valid'] == 9500)
        self.check('bootstrap_stability_reported', summary['status'] == ('COMPLETE' if valid_count >= 9500 else 'UNSTABLE_BOOTSTRAP'))
        reconstructed_samples = np.stack([np.column_stack([boot[a][m] for m in ('spearman', 'mae', 'rmse')]) for a in ('A', 'B', 'C')], axis=1)
        with np.load(OUT / 'R_bootstrap_samples.npz') as z:
            self.check('all_saved_bootstrap_draws', z['arms'].astype(str).tolist() == ['A', 'B', 'C'] and
                       z['metric_names'].astype(str).tolist() == ['spearman', 'mae', 'rmse'] and
                       np.allclose(z['metrics'], reconstructed_samples, atol=1e-10, rtol=1e-10, equal_nan=True))
        for arm in ('A', 'B', 'C'):
            if 'CI95' in summary['arms'][arm]:
                for metric_name in ('spearman', 'mae', 'rmse'):
                    expected = np.quantile(boot[arm][metric_name][finite], [0.025, 0.975])
                    self.check('R_' + arm + '_' + metric_name + '_CI95', np.allclose(expected, summary['arms'][arm]['CI95'][metric_name], atol=1e-9, rtol=1e-9))
        for comparison in ('B-A', 'C-B', 'C-A'):
            new, old = comparison.split('-')
            for metric_name in ('spearman', 'mae', 'rmse'):
                delta = boot[new][metric_name][finite] - boot[old][metric_name][finite]
                record = summary['comparisons'][comparison][metric_name]
                expected_delta = point[new][metric_name] - point[old][metric_name]
                self.check('R_' + comparison + '_' + metric_name + '_point', math.isclose(record['mean'], expected_delta, abs_tol=1e-10, rel_tol=1e-10))
                for key, quantiles in [('CI95', [0.025, 0.975]), ('CI97_5', [0.0125, 0.9875])]:
                    self.check('R_' + comparison + '_' + metric_name + '_' + key,
                               np.allclose(record[key], np.quantile(delta, quantiles), atol=1e-9, rtol=1e-9))
        for comparison in ('B-A', 'C-B'):
            low, high = summary['comparisons'][comparison]['spearman']['CI97_5']
            decision = ('UNSTABLE_BOOTSTRAP' if valid_count < 9500 else 'IMPROVEMENT_SUPPORTED' if low > 0
                        else 'DEGRADATION_SUPPORTED' if high < 0 else 'INSUFFICIENT_EVIDENCE')
            self.check('R_' + comparison + '_decision', summary['formal_decisions'][comparison] == decision)
        exported_internal = rows(OUT / 'internal_metrics.csv')
        lookup = {(int(r['seed']), r['arm']): r for r in exported_internal}
        self.check('internal_metrics_complete', len(exported_internal) == len(lookup) == 90)
        nonr = {r['candidate_id']: r for r in self.groups['N']}
        internal_scores = {}
        for spec in self.splits:
            for arm in ('A', 'B', 'C'):
                keys, values = self.predictions[f'internal/{spec["seed"]}/{arm}']
                y = np.array([float(nonr[key]['gbsa']) for key in keys])
                score = metric(y, values)
                internal_scores[(spec['seed'], arm)] = score
                for name, value in score.items():
                    self.check(f'internal/{spec["seed"]}/{arm}/metric_{name}',
                               math.isclose(float(lookup[(spec['seed'], arm)][name]), value, abs_tol=1e-10, rel_tol=1e-10))
        internal = read(OUT / 'internal_summary.json')
        self.check('internal_summary_scope', internal['seeds'] == 30 and internal['new_training_rows_per_split'] == 720 and internal['validation_rows_per_split'] == 180)
        for arm in ('A', 'B', 'C'):
            for name in ('spearman', 'mae', 'rmse'):
                values = np.array([internal_scores[(s['seed'], arm)][name] for s in self.splits])
                expected = {'mean': values.mean(), 'median': np.median(values), 'q10': np.quantile(values, .1), 'q90': np.quantile(values, .9)}
                self.check('internal_' + arm + '_' + name + '_summary', set(internal['arms'][arm][name]) == set(expected) and
                           all(math.isclose(internal['arms'][arm][name][k], value, rel_tol=1e-10, abs_tol=1e-10) for k, value in expected.items()))
        for comparison in ('B-A', 'C-B', 'C-A'):
            new, old = comparison.split('-')
            for name in ('spearman', 'mae', 'rmse'):
                values = np.array([internal_scores[(s['seed'], new)][name] - internal_scores[(s['seed'], old)][name] for s in self.splits])
                signed = values if name == 'spearman' else -values
                expected = {'mean': values.mean(), 'median': np.median(values), 'q10': np.quantile(values, .1), 'q90': np.quantile(values, .9),
                            'better': int(np.count_nonzero(signed > 0)), 'ties': int(np.count_nonzero(signed == 0)), 'worse': int(np.count_nonzero(signed < 0))}
                self.check('internal_' + comparison + '_' + name + '_summary', set(internal['comparisons'][comparison][name]) == set(expected) and
                           all(math.isclose(internal['comparisons'][comparison][name][k], value, rel_tol=1e-10, abs_tol=1e-10) for k, value in expected.items()))
        independent = {'R_valid_rows': len(valid), 'R_point_metrics': point, 'bootstrap_valid_draws': valid_count,
                       'internal_points_recomputed': len(internal_scores),
                       'sampling_unit': 'same sequence indices paired across arms',
                       'overlapping_internal_splits_are_not_independent_test_samples': True}
        save(OUT / 'independent_recomputed_summary.json', independent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inputs-only', action='store_true')
    mode.add_argument('--pre-reveal', action='store_true')
    mode.add_argument('--post-reveal', action='store_true')
    args = parser.parse_args()
    audit = Audit()
    wall, cpu = time.time(), time.process_time()
    name = 'input_independent_audit.json' if args.inputs_only else 'pre_reveal_audit.json' if args.pre_reveal else 'post_reveal_audit.json'
    try:
        if args.inputs_only:
            audit.inputs()
        else:
            audit.predictions_before_reveal()
            if args.post_reveal:
                audit.post_reveal()
            else:
                audit.check('R_not_yet_revealed', not (ROOT / 'runs/one_shot_1000_predict_gain_v2_20261031/checkpoints/label_returns_v2/R_revealed.json').exists())
        status, error = 'PASS', None
    except Exception as exc:
        status, error = 'FAIL', type(exc).__name__ + ': ' + str(exc)
    result = {'status': status, 'checks_total': len(audit.checks), 'checks': audit.checks, 'error': error,
              'wall_seconds': time.time() - wall, 'CPU_seconds': time.process_time() - cpu,
              'R_truth_read': audit.R_truth_read, 'model_calls_added': 0,
              'implementation_validation_functions_imported': False}
    save(OUT / name, result)
    print(json.dumps({k: result[k] for k in ('status', 'checks_total', 'error', 'R_truth_read', 'model_calls_added')}))
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
