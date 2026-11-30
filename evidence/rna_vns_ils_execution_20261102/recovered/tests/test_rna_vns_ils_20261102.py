"""Isolated CPU contracts for finite-pool RNA search and measurement selection."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.rna_vns_ils_20261102 import common, domain, search, selection, budget, pipeline, entrypoint

OUTPUT = None


class SearchContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.reference, _ = common.dataset()
        cls.domain = domain.build(cls.frame, common.original_R())
        cls.valley_keys = {0} | set(common.neighbors(0)) | set(common.neighbors(0, 2))
        cls.valley = {k: 0.0 if k == 0 else 1.0 if common.hamming(0, k) == 1 else -2.0 for k in cls.valley_keys}

    def path(self, name):
        path = OUTPUT / self._testMethodName / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def test_coordinates_roundtrip_and_scaffold(self):
        for number in [0, 1, 1234567, 4**12-1]:
            sequence = common.sequence(number, self.reference)
            self.assertEqual(common.key(sequence), number)
            self.assertEqual(common.encode(common.decode(number)), number)
            self.assertEqual(len(sequence), 149)
            self.assertTrue(all(sequence[i] == self.reference[i] for i in range(149) if i+1 not in common.POSITIONS))

    def test_complete_neighbor_counts_and_distance(self):
        for radius, size in [(1, 36), (2, 594)]:
            values = list(common.neighbors(1234567, radius))
            self.assertEqual(len(values), len(set(values)))
            self.assertEqual(len(values), size)
            self.assertTrue(all(common.hamming(1234567, k) == radius for k in values))

    def test_frozen_pool_and_R_identity(self):
        self.assertEqual(len(self.domain['X']), 153137)
        self.assertEqual(len(self.domain['P']), 151133)
        self.assertFalse(self.domain['X'] & {r['key'] for r in self.domain['reserved']})
        expected = common.rows(ROOT / 'reports/rna_vns_ils_plan_20261102/cpu_preflight/pre_anchor_candidates.csv')
        self.assertEqual([r['candidate_id'] for r in self.domain['preanchors']], [r['candidate_id'] for r in expected])

    def test_uniform_reference_and_random_doubles_before_scores(self):
        self.assertEqual(len(self.domain['uniform']), 32768)
        for rank, row in enumerate(self.domain['preanchors'], 1):
            parent = common.key(row['Sequence'])
            expected = random.Random(2026110700+rank).sample(sorted(common.neighbors(parent, 2)), 7)
            self.assertEqual(self.domain['random_doubles'][parent], expected)

    def test_unqueried_prediction_rejected(self):
        oracle = search.QueryOracle({1: 2.0}, {1}, 1)
        with self.assertRaisesRegex(common.ContractError, 'UNQUERIED'):
            oracle.score(1)
        self.assertEqual(len(oracle.trace), 0)

    def test_cache_and_sorted_budget_truncation(self):
        oracle = search.QueryOracle({k: float(k) for k in range(10)}, set(range(10)), 3)
        oracle.request([8, 4, 2, 1], 'single')
        self.assertEqual([r[0] for r in oracle.trace], [1, 2, 4])
        oracle.request([2, 1], 'single')
        self.assertEqual(len(oracle.trace), 3)
        self.assertNotIn(8, oracle.seen)

    def test_outside_pool_and_nonfinite_stop(self):
        oracle = search.QueryOracle({1: float('nan')}, {1}, 5)
        with self.assertRaisesRegex(common.ContractError, 'OUTSIDE'):
            oracle.request([2], 'single')
        with self.assertRaisesRegex(common.ContractError, 'NONFINITE'):
            oracle.request([1], 'single')

    def test_directed_double_crosses_single_barrier(self):
        candidates = sorted(common.neighbors(0, 2))
        ranked = search.directed(0, candidates, self.valley)
        self.assertEqual(ranked[0]['flag'], 'QUALIFIED')
        self.assertEqual(ranked[0]['key'], min(candidates))
        self.assertEqual(ranked[0]['epsilon'], -4.0)

    def test_negative_epsilon_without_improvement_not_qualified(self):
        child = min(common.neighbors(0, 2))
        first, second = common.single_support(0, child)
        ranked = search.directed(0, [child], {0: 0., first: 1., second: 1., child: .5})
        self.assertLess(ranked[0]['epsilon'], 0)
        self.assertEqual(ranked[0]['flag'], 'FALLBACK_NO_PREDICTED_BARRIER')

    def test_directed_missing_single_support_flagged(self):
        child = min(common.neighbors(0, 2))
        result = search.directed(0, [child], {0: 0., child: -1.})
        self.assertEqual(result[0]['flag'], 'INCOMPLETE_SINGLE_SUPPORT')

    def test_random_double_freezes_landing_and_charges_screen(self):
        geometry = search.Geometry(self.valley_keys)
        result = search.search('R0', 11, 0, [0]*8, geometry, self.valley_keys-{0}, self.valley, 800, 1)
        event = result['events'][0]
        expected = random.Random(11*64+1).choice(sorted(common.neighbors(0, 2)))
        self.assertEqual(event['random_landing_frozen'], expected)
        self.assertEqual(event['selected'], expected)
        self.assertEqual(sum(r[3] == 'double' for r in result['trace']), 594-sum(common.hamming(0, k) == 2 for k in result['initial_points']))

    def test_directed_search_selects_paid_candidate(self):
        result = search.search('D0', 11, 0, [0]*8, search.Geometry(self.valley_keys), self.valley_keys-{0}, self.valley, 800, 1)
        event = result['events'][0]
        self.assertEqual(event['directed_record']['flag'], 'QUALIFIED')
        self.assertIn(event['selected'], result['seen'])
        self.assertEqual(common.hamming(0, event['selected']), 2)

    def test_missing_neighbors_are_pool_boundary(self):
        universe = {0} | set(list(common.neighbors(0))[:9])
        result = search.search('G', 4, 0, [0]*8, search.Geometry(universe), universe-{0}, {k: float(k != 0) for k in universe}, 20, 1)
        self.assertEqual(result['events'][0]['stall_type'], 'POOL_BOUNDARY')

    def test_paired_starts_and_query_limits(self):
        results = [search.search(arm, 7, 0, [0]*8, search.Geometry(self.valley_keys), self.valley_keys-{0}, self.valley, 64, 20) for arm in common.ARMS]
        self.assertTrue(all(r['initial_points'] == results[0]['initial_points'] for r in results))
        self.assertTrue(all(len(r['trace']) <= 64 and len({x[0] for x in r['trace']}) == len(r['trace']) for r in results))

    def test_archive_capacity_ties_and_balanced_restart(self):
        archive = search.RegionalArchive([0, 4**12-1])
        for k in range(20):
            archive.observe(k, 1.)
        archive.observe(4**12-1, -2.)
        self.assertTrue(all(len(v) <= 4 for v in archive.cells.values()))
        first = archive.restart()[1]
        second = archive.restart()[1]
        self.assertNotEqual(first, second)
        for members in archive.cells.values():
            self.assertEqual(list(members), sorted(members))

    def test_archive_only_contains_charged_queries(self):
        result = search.search('R1', 9, 0, [0]*8, search.Geometry(self.valley_keys), self.valley_keys-{0}, self.valley, 300, 30)
        self.assertTrue(set(k for members in result['archive'].values() for k in members) <= set(result['seen']))

    def test_nomination_overlap_retains_eighty_per_arm(self):
        results = [{'arm': arm, 'block': block, 'seen': {100+block*10+i: float(i) for i in range(10)}} for arm in common.ARMS for block in range(8)]
        nominated = selection.nominate(results, set(), set())
        self.assertEqual(len(nominated), 400)
        self.assertEqual(len({r['key'] for r in nominated}), 80)
        self.assertTrue(all(len([r for r in nominated if r['arm'] == arm]) == 80 for arm in common.ARMS))

    def test_incomplete_nominations_stop(self):
        results = [{'arm': arm, 'block': block, 'seen': {1: 0.}} for arm in common.ARMS for block in range(8)]
        with self.assertRaisesRegex(common.ContractError, 'INCOMPLETE_NOMINATIONS'):
            selection.nominate(results, set(), set())

    def test_coverage_excludes_R_and_maximizes_distance(self):
        distant = 4**12-1
        alternative = common.encode('U'*11+'A')
        selected = selection.cover({1, distant, alternative}, {0}, 1, {distant})
        self.assertEqual(selected, [alternative])

    def test_observed_neighborhood_identity_failure_and_sealed_R(self):
        single = [{'key': k, 'gbsa': 1., 'measurement_status': 'pass', 'QC': 'pass'} for k in common.neighbors(0)]
        double = [{'key': min(common.neighbors(0, 2)), 'gbsa': -2., 'measurement_status': 'pass', 'QC': 'pass'}]
        self.assertEqual(selection.observed_neighborhood(0, 0., single, double), 'OBSERVED_DOUBLE_ESCAPE')
        for bad in [single[:-1], single[:-1]+[single[0]], single[:-1]+[{**single[-1], 'QC': 'fail'}], single[:-1]+[{**single[-1], 'gbsa': ''}], single[:-1]+[{**single[-1], 'sealed_R': True}]]:
            self.assertEqual(selection.observed_neighborhood(0, 0., bad, double), 'UNRESOLVED_NEIGHBORHOOD')

    def test_improving_single_disproves_local_optimum(self):
        single = [{'key': k, 'gbsa': -1., 'measurement_status': 'pass', 'QC': 'pass'} for k in common.neighbors(0)]
        self.assertEqual(selection.observed_neighborhood(0, 0., single, []), 'NOT_SINGLE_STEP_OPTIMUM')

    def test_budget_failure_charged_and_no_expansion(self):
        path = self.path('ledger.json')
        ledger = budget.Ledger(path, 0, clock=lambda: 1)
        ledger.charge(predicts_attempted=599, views_charged=4792)
        with self.assertRaisesRegex(common.ContractError, 'BUDGET'):
            ledger.charge(predicts_attempted=1, views_charged=8)
        self.assertEqual(common.read(path)['predicts_attempted'], 599)
        self.assertEqual(common.read(path)['predicts_completed'], 0)

    def test_deadlines_and_device_specific_GPU_cap(self):
        ledger = budget.Ledger(self.path('ledger.json'), 0, clock=lambda: 86401)
        with self.assertRaisesRegex(common.ContractError, 'CALENDAR'):
            ledger.tick()
        ledger.clock = lambda: 21601
        ledger.model_started = 0
        with self.assertRaisesRegex(common.ContractError, 'MODEL_WALL'):
            ledger.tick()
        self.assertEqual(budget.gpu_limit(10, 8), 6.)
        self.assertEqual(budget.gpu_limit(12, 12), 9.5)
        with self.assertRaisesRegex(common.ContractError, 'HEADROOM'):
            budget.gpu_limit(10, 3)

    def test_native_eight_view_adapter_on_synthetic_backend(self):
        import numpy as np
        from scripts.reproduction.rna_vns_ils_20261102.model_runtime import predict_canonical
        class Backend:
            def __init__(self):
                self.model_ = SimpleNamespace(_inference_forward=lambda x: x)
            def _batch_forward(self, X):
                self.model_._inference_forward(SimpleNamespace(shape=(8, len(X), 48), dtype='torch.float32'))
                return np.full((8, len(X)), -3.)
            def predict(self, X, output_type):
                return self._batch_forward(X).mean(axis=0)
        fake_torch = SimpleNamespace(inference_mode=contextlib.nullcontext, is_grad_enabled=lambda: False,
                    is_autocast_enabled=lambda _: False, cuda=SimpleNamespace(synchronize=lambda: None))
        ledger = budget.Ledger(self.path('ledger.json'), time.time())
        result = predict_canonical(Backend(), list(range(257)), lambda keys: keys,
                    SimpleNamespace(inverse_transform=lambda x: x), ledger, self.path('blocks'), fake_torch)
        self.assertEqual(result, [-3.]*257)
        self.assertEqual(ledger.values['predicts_attempted'], 2)
        self.assertEqual(ledger.values['views_charged'], 16)

    def test_resume_and_ingest_never_reenter_generation(self):
        spec = importlib.util.spec_from_file_location('VNS_test_runner', ROOT / 'scripts/run_experiment.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        isolated = self.path('workspace')
        run = isolated / 'runs/fixture'
        (run / 'checkpoints').mkdir(parents=True)
        common.write(run / 'config.json', {'entrypoint': 'scripts/reproduction/rna_vns_ils_20261102/entrypoint.py'})
        common.write(run / 'checkpoints/PARKED', {'status': 'awaiting_labels'})
        with patch.object(runner, 'PROJECT_ROOT', isolated), patch.object(runner, 'run_child') as child:
            self.assertEqual(runner.resume_run('fixture', None), 3)
            self.assertEqual(runner.resume_run('fixture', 'labels.csv'), 2)
            self.assertEqual(runner.resume_run('fixture', None, 'PROTOCOL'), 2)
            child.assert_not_called()
        self.assertTrue((run / 'checkpoints/PARKED').exists())

    def test_generation_preflight_failure_is_not_retried(self):
        isolated = self.path('workspace')
        with patch.object(entrypoint, 'ROOT', isolated), patch('scripts.reproduction.rna_vns_ils_20261102.preflight.inspect', return_value={'status': 'READY_FOR_EXPLICIT_GPU_RUN'}), patch.object(entrypoint, 'dataset', side_effect=common.ContractError('CPU_FIXTURE_DATA_STOP')):
            with self.assertRaisesRegex(common.ContractError, 'CPU_FIXTURE_DATA_STOP'):
                entrypoint.generate(isolated / 'runs/x/metrics.csv', isolated)
            with self.assertRaises(FileExistsError):
                entrypoint.generate(isolated / 'runs/y/metrics.csv', isolated)
        self.assertTrue((isolated / 'reports' / common.TAG / 'FAILED.json').exists())

    def test_production_query_cap_on_all_five_arms(self):
        prediction = {k: -60.+((k*1103515245+12345) & 65535)/4096 for k in self.domain['X']}
        anchors = domain.choose_anchors(self.domain, prediction)
        geometry = search.Geometry(self.domain['X'])
        for arm in common.ARMS:
            result = search.search(arm, 2026110501, 0, anchors, geometry, self.domain['P'], prediction, 4096, 4096)
            self.assertEqual(len(result['trace']), 4096)
            self.assertTrue(all(r[0] in self.domain['X'] for r in result['trace']))

    def test_paired_summary_direction_and_constant_interval(self):
        records = [{'G': 1., 'R0': 1., 'D0': 0., 'R1': 1., 'D1': 0.} for _ in range(30)]
        result = pipeline.paired_summary(records)
        self.assertEqual(result[0]['mean_benefit'], 1.)
        self.assertEqual(result[0]['CI95'], [1., 1.])
        self.assertEqual(result[0]['wins'], 30)
        self.assertTrue(all(0 <= r['Holm_p'] <= 1 for r in result[1:]))

    def test_failed_native_call_retains_attempt_and_views(self):
        from scripts.reproduction.rna_vns_ils_20261102.model_runtime import predict_canonical
        class Backend:
            model_ = SimpleNamespace(_inference_forward=lambda x: x)
            def _batch_forward(self, X):
                return X
            def predict(self, X, output_type):
                raise RuntimeError('CPU_FIXTURE_PREDICTION_FAILURE')
        ledger = budget.Ledger(self.path('ledger.json'), time.time())
        fake = SimpleNamespace(inference_mode=contextlib.nullcontext)
        with self.assertRaisesRegex(RuntimeError, 'CPU_FIXTURE'):
            predict_canonical(Backend(), [0], lambda x: x, None, ledger, self.path('blocks'), fake)
        self.assertEqual(ledger.values['predicts_attempted'], 1)
        self.assertEqual(ledger.values['views_charged'], 8)
        self.assertEqual(ledger.values['predicts_completed'], 0)

    def test_full_1000_packet_isolated_CPU_fixture(self):
        import numpy as np
        task = self.path('packet')
        task.mkdir()
        prediction = {k: -60.+((k*1103515245+12345) & 65535)/4096 for k in sorted(self.domain['X'])}
        domain.save(self.domain, task)
        np.savez_compressed(task / 'predictions.npz', keys=np.asarray(sorted(prediction), dtype=np.uint32),
                            prediction=np.asarray([prediction[k] for k in sorted(prediction)]))
        output = pipeline.finish_packet(task, self.domain, self.reference, prediction, cap=512, transitions=512, fixture=True)
        self.assertEqual(len(output), 1000)
        self.assertEqual(sum(r['R_external_holdout'] for r in output), 100)
        self.assertTrue(all(r['gbsa'] == '' for r in output))
        common.write(OUTPUT / 'integration_fixture.json', {'task': str(task), 'fixture_only': True, 'search_query_cap': 512,
                     'production_query_cap': 4096, 'prediction_source': 'SYNTHETIC_CPU_TABLE'})


def execute(output):
    global OUTPUT
    OUTPUT = output
    output.mkdir(parents=True, exist_ok=False)
    started, cpu = time.perf_counter(), time.process_time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SearchContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    success = result.wasSuccessful()
    if success:
        from scripts.reproduction.rna_vns_ils_20261102.independent_audit import audit_packet
        task = Path(common.read(output / 'integration_fixture.json')['task'])
        audit = audit_packet(task, ROOT, fixture=True)
        common.write(output / 'independent_audit.json', audit)
        expected = common.read(ROOT / 'evidence/rna_vns_ils_impl_20261102/baseline/files.json')
        for relative, name in expected.items():
            if relative != 'scripts/run_experiment.py':
                common.require((ROOT / relative).read_bytes() == (ROOT / 'evidence/rna_vns_ils_impl_20261102/baseline' / name).read_bytes(), 'PRESERVED_FILE_CHANGED:'+relative)
    common.require(not any(k == 'torch' or k == 'tabicl' or k.startswith(('torch.', 'tabicl.')) for k in sys.modules), 'MODEL_LIBRARY_IMPORTED_DURING_CPU_TESTS')
    receipt = {'success': success, 'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
               'model_calls_added': 0, 'GPU_views_added': 0, 'measurement_submissions': 0,
               'CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-started}
    common.write(output / 'CPU_tests.json', receipt)
    return receipt


if __name__ == '__main__':
    folder = ROOT / 'evidence' / ('rna_vns_CPU_' + str(time.time_ns()))
    raise SystemExit(0 if execute(folder)['success'] else 1)
