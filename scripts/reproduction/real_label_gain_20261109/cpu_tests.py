"""CPU contracts for query isolation, label handling and finite call budgets."""
import copy
import io
from contextlib import contextmanager
import uuid
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import (CFG, OUT, ROOT, POSITIONS, Ledger, arm_training, code_text, codes,
                     features, gpu_limit, load_groups, read, table, validate_groups,
                     validate_split, write)


@contextmanager
def fixture_directory():
    path = ROOT / 'evidence/real_label_gain_20261109/cpu_fixtures' / uuid.uuid4().hex[:12]
    path.mkdir(parents=True, exist_ok=False)
    yield path


def fixture():
    groups = {}
    index = 0
    for name, count in [('D0', 2004), ('N', 900), ('S', 379), ('R', 100)]:
        values = []
        for _ in range(count):
            code = ''.join('ACGU'[(index >> offset) & 3] for offset in range(22, -1, -2))
            sequence = list('A' * 149)
            for site, base in zip(POSITIONS, code):
                sequence[site - 1] = base
            record = {'candidate_id': f'id_{index:04d}', 'Sequence': ''.join(sequence)}
            if name == 'R':
                record['code'] = code
            else:
                record.update(gbsa=str(-50 - index / 100), dock='', length='149')
            values.append(record)
            index += 1
        groups[name] = values
    return groups


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = fixture()

    def test_legal_data_and_missing_dock(self):
        validate_groups(self.groups, 'A' * 149)
        self.assertTrue(all(r['dock'] == '' for r in self.groups['S']))

    def test_R_truth_file_rejected(self):
        groups = copy.deepcopy(self.groups)
        groups['R'][0]['gbsa'] = '-3'
        with self.assertRaisesRegex(AssertionError, 'R_FILE_MUST_BE_IDENTITY_ONLY'):
            validate_groups(groups, 'A' * 149)

    def test_duplicate_and_scaffold_rejected(self):
        groups = copy.deepcopy(self.groups)
        groups['S'][0]['Sequence'] = groups['N'][0]['Sequence']
        with self.assertRaisesRegex(AssertionError, 'DUPLICATE_SEQUENCE'):
            validate_groups(groups, 'A' * 149)
        groups = copy.deepcopy(self.groups)
        groups['S'][0]['Sequence'] = 'C' + groups['S'][0]['Sequence'][1:]
        with self.assertRaisesRegex(AssertionError, 'SCAFFOLD_MISMATCH'):
            validate_groups(groups, 'A' * 149)

    def test_nonfinite_training_label_rejected(self):
        groups = copy.deepcopy(self.groups)
        groups['S'][0]['gbsa'] = 'nan'
        with self.assertRaisesRegex(AssertionError, 'INVALID_TRAIN_LABEL'):
            validate_groups(groups, 'A' * 149)

    def test_split_and_arm_isolation(self):
        ids = [r['candidate_id'] for r in self.groups['N']]
        spec = {'seed': 1, 'train_ids': ids[:720], 'val_ids': ids[720:]}
        validate_split(spec, ids)
        arms = arm_training(self.groups, spec['train_ids'])
        self.assertEqual([len(arms[k]) for k in 'ABC'], [2004, 2724, 3103])
        for records in arms.values():
            self.assertFalse(set(spec['val_ids']).intersection(r['candidate_id'] for r in records))
        self.assertEqual([len(x) for x in arm_training(self.groups).values()], [2004, 2904, 3283])
        spec['val_ids'][0] = spec['train_ids'][0]
        with self.assertRaisesRegex(AssertionError, 'SPLIT_OVERLAP'):
            validate_split(spec, ids)

    def test_one_hot_excludes_measurement_columns(self):
        records = copy.deepcopy(self.groups['N'][:3])
        before = features(codes(records))
        for r in records:
            r['gbsa'], r['dock'] = '999999', '-777777'
        np.testing.assert_array_equal(before, features(codes(records)))
        self.assertEqual(before.shape, (3, 48))
        np.testing.assert_array_equal(before.sum(axis=1), np.full(3, 12))

    def test_budget_and_deadline(self):
        with fixture_directory() as folder:
            plan = {'limits': {'model_loads_attempted': 1, 'predicts_attempted': 1},
                    'created_unix': time.time(), 'numeric_cutoff_seconds': 100,
                    'model_process_wall_seconds': 100}
            ledger = Ledger(plan, Path(folder) / 'ledger.json')
            ledger.charge('model_loads_attempted')
            with self.assertRaisesRegex(AssertionError, 'CALL_BUDGET'):
                ledger.charge('model_loads_attempted')
            ledger.charge('predicts_attempted')
            self.assertEqual(read(ledger.path)['predicts_attempted'], 1)
            with self.assertRaisesRegex(AssertionError, 'NO_AUTOMATIC_RETRY'):
                Ledger(plan, ledger.path)
            ledger.started -= 101
            with self.assertRaisesRegex(AssertionError, 'MODEL_PROCESS_DEADLINE'):
                ledger.tick()

    def test_actual_device_limit(self):
        self.assertEqual(gpu_limit(32, 31.5), 25.5)
        self.assertEqual(gpu_limit(10, 8.1), 6.0)
        with self.assertRaisesRegex(AssertionError, 'INSUFFICIENT_GPU_HEADROOM'):
            gpu_limit(32, 3)

    def test_query_leakage_stops_before_fit(self):
        from .entrypoint import run_arm
        runtime = SimpleNamespace(ledger=SimpleNamespace(tick=lambda: None),
                                  fit=lambda *args: self.fail('fit reached before identity rejection'))
        with fixture_directory() as folder:
            training = self.groups['D0'][:1]
            with self.assertRaisesRegex(AssertionError, 'QUERY_IN_TRAINING'):
                run_arm(runtime, training, training, Path(folder) / 'arm')

    def test_frozen_real_identity_inputs_and_all_splits(self):
        groups = load_groups()
        specs = read(CFG / 'shared_splits.json')
        self.assertEqual(len(specs), 30)
        self.assertEqual(len({s['seed'] for s in specs}), 30)
        for spec in specs:
            validate_split(spec, [r['candidate_id'] for r in groups['N']])


def execute(output):
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Rules))
    receipt = {'success': result.wasSuccessful(), 'tests': result.testsRun,
               'failures': len(result.failures), 'errors': len(result.errors),
               'model_calls_added': 0, 'R_truth_read': False, 'details': stream.getvalue()}
    write(OUT / 'CPU_RULE_TESTS_PASS.json' if result.wasSuccessful() else OUT / 'CPU_RULE_TESTS_FAILED.json', receipt)
    table(output, [{'status': 'CPU_RULE_TESTS_PASS' if result.wasSuccessful() else 'CPU_RULE_TESTS_FAILED',
                    'tests': result.testsRun, 'model_calls_added': 0}])
    print(stream.getvalue(), flush=True)
    return 0 if result.wasSuccessful() else 1
