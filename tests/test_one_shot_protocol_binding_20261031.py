"""CPU fixtures for protocol-only binding without candidate/model execution."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.one_shot_1000_design_v1_20261030 import protocol_binding as binding
from scripts import run_experiment as runner

EVIDENCE = ROOT / 'evidence' / binding.TAG / 'protocol_binding_20261031'


class ProtocolMetadataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_base = ROOT / 'evidence' / ('protocol_cpu_' + str(time.time_ns())[-10:])
        cls.fixture_base.mkdir(parents=True)

    def setUp(self):
        names = sorted(n for n in dir(type(self)) if n.startswith('test_'))
        self.root = self.fixture_base / f'{names.index(self._testMethodName):02d}'
        self.root.mkdir()
        paths = list(binding.FROZEN_FILES) + [
            f'runs/{binding.TAG}/PARKED',
            f'runs/{binding.TAG}/checkpoints/PARKED',
            f'runs/{binding.TAG}/checkpoints/state.json',
            'data/active_dataset.json', 'data/registry.csv',
            'data/latest_20261021/dataset.csv']
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        self.run = self.root / 'runs' / binding.TAG
        self.checkpoint = self.run / 'checkpoints'
        self.before = {p: (self.root / p).read_bytes() for p in binding.FROZEN_FILES}

    def bind(self, protocol=binding.PENDING):
        return binding.bind_protocol(self.root, binding.TAG, protocol)

    def assert_frozen(self):
        self.assertTrue(all((self.root / p).read_bytes() == content
                            for p, content in self.before.items()))
        self.assertFalse((self.run / 'DONE').exists())
        self.assertEqual(binding.read(self.checkpoint / 'state.json')['status'], 'awaiting_labels')

    def test_prepare_pending_preserves_originals_and_all_R_flags(self):
        result = self.bind()
        self.assertEqual(result['protocol_id'], binding.PENDING)
        self.assertTrue(result['initialized'])
        self.assertFalse(result['changed'])
        self.assertEqual(result['approved_protocols'], [])
        _, ledger = binding.csv_rows(self.checkpoint / 'ledger.csv')
        self.assertEqual(len(ledger), 1000)
        self.assertEqual(sum(r['R_external_holdout'] == 'True' for r in ledger), 100)
        self.assertTrue(all(r['gbsa'] == '' for r in ledger))
        self.assert_frozen()

    def test_bind_known_protocol_changes_metadata_only(self):
        pending = self.bind()
        old_revision = self.checkpoint / pending['handoff_directory']
        old_bytes = (old_revision / 'candidates_1000.csv').read_bytes()
        result = self.bind('CPU_FIXTURE_MMGBSA_V1')
        self.assertEqual(result['revision'], 1)
        self.assertEqual(result['approved_protocols'], ['CPU_FIXTURE_MMGBSA_V1'])
        packet = self.checkpoint / result['handoff_directory']
        for name in binding.PACKET_FILES:
            source = self.root / 'reports' / binding.TAG / name
            if name.endswith('.csv') and 'protocol_id' in binding.csv_rows(source)[0]:
                fields, original = binding.csv_rows(source)
                out_fields, updated = binding.csv_rows(packet / name)
                self.assertEqual(fields, out_fields)
                for a, b in zip(original, updated):
                    self.assertEqual(b['protocol_id'], 'CPU_FIXTURE_MMGBSA_V1')
                    b['protocol_id'] = a['protocol_id']
                    self.assertEqual(a, b)
            else:
                self.assertEqual(source.read_bytes(), (packet / name).read_bytes())
        for path in [self.run / 'PARKED', self.checkpoint / 'PARKED', self.checkpoint / 'state.json']:
            value = binding.read(path)
            body = value['parked_detail'] if path == self.run / 'PARKED' else value
            self.assertEqual(body['protocol_id'], 'CPU_FIXTURE_MMGBSA_V1')
        self.assertEqual(old_bytes, (old_revision / 'candidates_1000.csv').read_bytes())
        self.assert_frozen()

    def test_same_protocol_is_idempotent(self):
        self.bind('CPU_FIXTURE_MMGBSA_V1')
        before = {p.relative_to(self.checkpoint): p.read_bytes()
                  for p in self.checkpoint.rglob('*') if p.is_file()}
        result = self.bind('CPU_FIXTURE_MMGBSA_V1')
        after = {p.relative_to(self.checkpoint): p.read_bytes()
                 for p in self.checkpoint.rglob('*') if p.is_file()}
        self.assertFalse(result['changed'])
        self.assertEqual(before, after)

    def test_rebind_before_labels_keeps_prior_revision(self):
        self.bind('CPU_FIXTURE_MMGBSA_V1')
        first = self.checkpoint / 'protocol_handoffs/revision_0000'
        original = (first / 'batch_manifest.json').read_bytes()
        result = self.bind('CPU_FIXTURE_MMGBSA_V2')
        events = [json.loads(x) for x in (self.checkpoint / 'protocol_changes.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(result['revision'], 1)
        self.assertEqual(events[-1]['from_protocol_id'], 'CPU_FIXTURE_MMGBSA_V1')
        self.assertEqual(events[-1]['to_protocol_id'], 'CPU_FIXTURE_MMGBSA_V2')
        self.assertEqual(original, (first / 'batch_manifest.json').read_bytes())
        self.assert_frozen()

    def test_blank_and_pending_downgrade_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'nonblank'):
            self.bind('  ')
        self.assertFalse((self.checkpoint / 'protocol_binding.json').exists())
        self.bind('CPU_FIXTURE_MMGBSA_V1')
        before = (self.checkpoint / 'protocol_changes.jsonl').read_bytes()
        with self.assertRaisesRegex(ValueError, 'cannot be reset'):
            self.bind(binding.PENDING)
        self.assertEqual(before, (self.checkpoint / 'protocol_changes.jsonl').read_bytes())

    def test_labels_and_QC_failure_prevent_binding(self):
        result = self.bind()
        path = self.checkpoint / result['handoff_directory'] / 'labels_return_template.csv'
        fields, records = binding.csv_rows(path)
        records[0]['measurement_status'] = 'fail'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        before = (self.checkpoint / 'protocol_changes.jsonl').read_bytes()
        with self.assertRaisesRegex(ValueError, 'already returned'):
            self.bind('CPU_FIXTURE_MMGBSA_V1')
        self.assertEqual(before, (self.checkpoint / 'protocol_changes.jsonl').read_bytes())

    def test_frozen_R_record_change_is_rejected(self):
        self.bind()
        path = self.root / 'reports' / binding.TAG / 'R100_frozen.json'
        record = binding.read(path)
        record['seed'] += 1
        binding.write_json(path, record)
        with self.assertRaisesRegex(ValueError, 'Frozen artifact changed'):
            self.bind('CPU_FIXTURE_MMGBSA_V1')

    def test_handoff_R_marker_change_is_rejected(self):
        result = self.bind()
        path = self.checkpoint / result['handoff_directory'] / 'labels_return_template.csv'
        fields, records = binding.csv_rows(path)
        records[0]['R_external_holdout'] = 'False'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        with self.assertRaisesRegex(ValueError, 'candidate metadata changed'):
            self.bind()

    def test_numeric_label_without_status_prevents_binding(self):
        result = self.bind()
        path = self.checkpoint / result['handoff_directory'] / 'labels_return_template.csv'
        fields, records = binding.csv_rows(path)
        records[0]['gbsa'] = '-55'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        with self.assertRaisesRegex(ValueError, 'already returned'):
            self.bind('CPU_FIXTURE_MMGBSA_V1')

    def test_unparked_state_and_dataset_change_are_rejected(self):
        path = self.checkpoint / 'state.json'
        original = path.read_bytes()
        state = binding.read(path)
        state['status'] = 'retrained'
        binding.write_json(path, state)
        with self.assertRaisesRegex(ValueError, 'not awaiting'):
            self.bind()
        path.write_bytes(original)
        active = binding.read(self.root / 'data/active_dataset.json')
        active['dataset_id'] = 'retired_fixture'
        binding.write_json(self.root / 'data/active_dataset.json', active)
        with self.assertRaisesRegex(ValueError, 'original active dataset'):
            self.bind()
        self.assertFalse((self.checkpoint / 'protocol_binding.json').exists())

    def test_runner_dispatch_never_calls_candidate_entrypoint(self):
        with patch.object(runner, 'PROJECT_ROOT', self.root), patch.object(
                runner, 'run_child', side_effect=AssertionError('candidate process must not start')):
            self.assertEqual(runner.resume_run(binding.TAG, None, binding.PENDING), 3)
            self.assertEqual(runner.resume_run(binding.TAG, None, None), 3)
        self.assert_frozen()

    def test_public_pin_api_and_ingest_rejection(self):
        with patch.object(runner, 'PROJECT_ROOT', self.root):
            result = runner.pin_protocol(self.run, 'CPU_FIXTURE_MMGBSA_V1')
            self.assertEqual(result['protocol_id'], 'CPU_FIXTURE_MMGBSA_V1')
            before = (self.checkpoint / 'protocol_changes.jsonl').read_bytes()
            with self.assertRaisesRegex(ValueError, 'metadata only'):
                runner.resume_run(binding.TAG, 'labels.csv', 'CPU_FIXTURE_MMGBSA_V2')
            self.assertEqual(before, (self.checkpoint / 'protocol_changes.jsonl').read_bytes())
        self.assert_frozen()

    def test_legacy_protocol_pin_still_updates_both_manifests(self):
        config = binding.read(self.run / 'config.json')
        config['name'] = 'legacy_protocol_fixture'
        config['entrypoint'] = 'scripts/loop/loop.py'
        binding.write_json(self.run / 'config.json', config)
        fingerprint = {'config': {'protocol_id': binding.PENDING}}
        binding.write_json(self.checkpoint / 'fingerprint.json', fingerprint)
        shutil.copy2(self.root / f'reports/{binding.TAG}/candidates_1000.csv', self.checkpoint / 'ledger.csv')
        manifest = {'protocol_id': binding.PENDING, 'fingerprint': fingerprint}
        oracle = self.checkpoint / 'pending_batches/batches/batch_001'
        oracle.mkdir(parents=True)
        binding.write_json(oracle / 'batch_manifest.json', manifest)
        binding.write_json(self.checkpoint / 'round_001_batch_manifest.json', manifest)
        with patch.object(runner, 'PROJECT_ROOT', self.root):
            result = runner.pin_protocol(self.run, 'CPU_FIXTURE_LEGACY_V1')
        self.assertTrue(result['changed'])
        for path in (oracle / 'batch_manifest.json', self.checkpoint / 'round_001_batch_manifest.json'):
            updated = binding.read(path)
            self.assertEqual(updated['protocol_id'], 'CPU_FIXTURE_LEGACY_V1')
            self.assertEqual(updated['fingerprint']['config']['approved_protocols'], 'CPU_FIXTURE_LEGACY_V1')


if __name__ == '__main__':
    started = time.time()
    cpu = time.process_time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolMetadataTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    modules = [name for name in sys.modules
               if name == 'torch' or name == 'tabicl'
               or name.startswith('scripts.reproduction.' + binding.TAG + '.model')]
    receipt = {'status': 'PASS_CPU_PROTOCOL_TESTS' if result.wasSuccessful() and not modules else 'FAILED',
               'tests_passed': result.testsRun - len(result.failures) - len(result.errors),
               'tests_failed': len(result.failures) + len(result.errors),
               'test_body_wall_seconds': time.time() - started,
               'test_body_CPU_seconds': time.process_time() - cpu,
               'fixture_root': str(ProtocolMetadataTest.fixture_base),
               'model_modules_loaded': modules, 'model_calls_added': 0,
               'measurement_submissions': 0}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    receipt_path = EVIDENCE / 'cpu_test_result.json'
    if receipt_path.exists():
        shutil.copy2(receipt_path, EVIDENCE / ('cpu_test_result_' + str(time.time_ns()) + '.json'))
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(0 if receipt['status'] == 'PASS_CPU_PROTOCOL_TESTS' else 1)
