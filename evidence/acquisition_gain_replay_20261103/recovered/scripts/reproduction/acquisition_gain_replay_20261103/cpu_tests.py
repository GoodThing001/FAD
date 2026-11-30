"""CPU checks of label boundaries, finite-pool allocation and failed call charging."""
import io
import time
import unittest
import numpy as np
from .common import CFG, OUT, data, read, write, table, validate_split, Ledger
from .acquisition import visible, queries, choose
from .statistics import metrics


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.keys, cls.y, _ = data()
        cls.spec = read(CFG/'shared_splits.json')[0]
        cls.view = visible(cls.frame, cls.keys, cls.spec)
        cls.q = queries(cls.view)
        cls.pred = {k: -float(k % 997)/100 for k in cls.q}
        cls.choices, cls.selection = choose(cls.view, cls.pred, cls.spec['seed'], cap=128, transitions=24)

    def test_equal_label_budget_and_no_holdout(self):
        allowed = {int(self.keys[i]) for i in self.spec['U']}
        heldout = {int(self.keys[i]) for i in self.spec['H']}
        for selected in self.choices.values():
            self.assertEqual(len(selected), 900)
            self.assertEqual(len(set(selected)), 900)
            self.assertLessEqual(set(selected), allowed)
            self.assertFalse(set(selected) & heldout)

    def test_heldout_and_unqueried_truth_cannot_change_selection(self):
        poisoned = [dict(row) for row in self.frame]
        for i in self.spec['U']+self.spec['H']:
            poisoned[i]['gbsa'] = str(1000000+i)
        other = visible(poisoned, self.keys, self.spec)
        self.assertEqual(self.view, other)
        selected, _ = choose(other, self.pred, self.spec['seed'], cap=128, transitions=24)
        self.assertEqual(self.choices, selected)

    def test_neighbor_shortages_are_not_imputed_labels(self):
        s = self.selection
        self.assertEqual(len(s['relations']), 400)
        self.assertEqual(s['complete_measured_N1_anchors'], 0)
        self.assertGreater(s['mechanism_available'].get('UNLABELABLE', 0), 0)
        self.assertEqual(len(s['M'])+len(s['S'])+len(s['C']), 900)
        self.assertEqual(s['unfilled_nomination_slots'], 400-len(s['nominations']))

    def test_split_overlap_is_rejected(self):
        invalid = {**self.spec, 'H': self.spec['H']+[self.spec['L'][0]]}
        with self.assertRaises(AssertionError):
            validate_split(invalid)

    def test_selected_universe_does_not_expand_to_virtual_mutants(self):
        pool = set(self.view.candidate_keys)
        virtual = set(self.q)-pool-set(self.view.known)
        self.assertTrue(virtual)
        self.assertFalse(virtual & set(self.choices['VNS']))

    def test_metrics_measure_prediction_not_search_minimum(self):
        perfect = metrics([1, 2, 3, 4], [1, 2, 3, 4])
        reverse = metrics([1, 2, 3, 4], [4, 3, 2, 1])
        self.assertAlmostEqual(perfect['spearman'], 1.)
        self.assertAlmostEqual(reverse['spearman'], -1.)
        self.assertEqual(perfect['mae'], 0.)

    def test_failed_prediction_attempt_is_not_refunded(self):
        ledger = object.__new__(Ledger)
        ledger.path = self.fixture/'ledger.json'
        ledger.started = time.time()
        ledger.plan = {'created_unix': time.time(), 'model_process_wall_seconds': 30, 'limits': {'predicts_attempted': 1}}
        ledger.values = {'predicts_attempted': 0}
        ledger.charge('predicts_attempted')
        with self.assertRaises(AssertionError):
            ledger.charge('predicts_attempted')
        self.assertEqual(read(ledger.path)['predicts_attempted'], 1)

    def test_real_R100_has_no_truth_in_fixture(self):
        fields = set(self.view.__dataclass_fields__)
        self.assertEqual(fields, {'known', 'candidate_keys'})
        self.assertEqual(len(self.view.known), 400)
        self.assertTrue(all(set(r) == {'gbsa', 'candidate_id'} for r in self.view.known.values()))


def execute(output):
    cpu, wall = time.process_time(), time.time()
    Rules.fixture = output.parent/'cpu_fixture'
    Rules.fixture.mkdir()
    buffer = io.StringIO()
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Rules))
    receipt = {'success': result.wasSuccessful(), 'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
               'CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.time()-wall, 'model_calls_added': 0, 'real_label_intakes': 0,
               'measurement_submissions': 0, 'R_reveals': 0}
    destination = output.parent/'cpu_evidence'
    destination.mkdir()
    (destination/'tests.txt').write_text(buffer.getvalue(), encoding='utf-8')
    write(destination/'receipt.json', receipt)
    if result.wasSuccessful():
        write(OUT/'CPU_RULE_TESTS_PASS.json', receipt)
    table(output, [{'status': 'PASS_CPU_RULES' if result.wasSuccessful() else 'FAIL_CPU_RULES', 'tests': result.testsRun}])
    print(buffer.getvalue(), flush=True)
    return 0 if result.wasSuccessful() else 1
