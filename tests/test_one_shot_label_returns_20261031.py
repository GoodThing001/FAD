"""CPU contracts for partial returns, revisions, nonR exports and R release."""
import contextlib
import csv
from datetime import datetime, timezone
import io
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
from scripts.reproduction.one_shot_1000_label_return_v1_20261031 import storage, intake, evaluation, cli

EVIDENCE = ROOT / 'evidence' / storage.TASK


class LabelReturnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ROOT / 'evidence' / ('lr_cpu_' + str(time.time_ns())[-8:])
        cls.base.mkdir()

    def setUp(self):
        names = sorted(name for name in dir(type(self)) if name.startswith('test_'))
        self.root = self.base / f'{names.index(self._testMethodName):02d}'
        self.root.mkdir()
        paths = list(binding.FROZEN_FILES) + [
            f'runs/{binding.TAG}/PARKED', f'runs/{binding.TAG}/checkpoints/PARKED',
            f'runs/{binding.TAG}/checkpoints/state.json',
            'data/active_dataset.json', 'data/registry.csv', 'data/latest_20261021/dataset.csv']
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        cp = self.root / 'runs' / binding.TAG / 'checkpoints'
        real_cp = ROOT / 'runs' / binding.TAG / 'checkpoints'
        for name in ('protocol_binding.json', 'fingerprint.json', 'batch_manifest.json',
                     'protocol_changes.jsonl', 'ledger.csv'):
            shutil.copy2(real_cp / name, cp / name)
        for name in ('protocol_frozen_records', 'protocol_initial_state', 'protocol_handoffs'):
            shutil.copytree(real_cp / name, cp / name)
        if self._testMethodName != 'test_pending_protocol_cannot_receive':
            binding.bind_protocol(self.root, binding.TAG, 'CPU_LABEL_RETURN_PROTOCOL_V1')
        storage.prepare(self.root)
        self.ctx = storage.Context(self.root)
        self.r = sorted(self.ctx.R)
        self.nonr = sorted(set(self.ctx.by_id) - self.ctx.R)
        self.input_number = 0

    def record(self, candidate_id, status='pass', gbsa='-54.123', reason=''):
        row = {key: '' for key in storage.FIELDS}
        row.update(batch_id=binding.TAG, candidate_id=candidate_id,
                   sequence=self.ctx.by_id[candidate_id]['sequence'], gbsa=gbsa,
                   measurement_status=status, protocol_id=self.ctx.protocol,
                   QC=status if status != 'pending' else '', failure_reason=reason,
                   job_id='CPU_JOB', conformation_id='CPU_CONF', calculation_seed='7',
                   result_revision='1', R_external_holdout=str(candidate_id in self.ctx.R))
        return row

    def input(self, records):
        self.input_number += 1
        path = self.root / f'input_{self.input_number}.csv'
        storage.write_csv(path, records)
        return path

    def snapshot(self):
        return {p.relative_to(self.ctx.store).as_posix(): p.read_bytes()
                for p in self.ctx.store.rglob('*') if p.is_file()}

    def invoke(self, *arguments):
        output = io.StringIO()
        with patch.object(cli, 'ROOT', self.root), patch.object(sys, 'argv', ['cli', *map(str, arguments)]):
            with contextlib.redirect_stdout(output):
                code = cli.main()
        self.assertEqual(code, 0, output.getvalue())
        return json.loads(output.getvalue())

    def expect_error(self, records, code):
        before = self.snapshot()
        with self.assertRaises(storage.ReturnError) as caught:
            intake.receive(self.root, self.input(records))
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(before, self.snapshot())

    def make_freeze(self):
        number = len(list(self.root.glob('freeze_request_*.json'))) + 1
        export = self.root / f'nonR_export_{number}.csv'
        intake.export_non_r(self.root, export)
        scorer = storage.read(self.root / f'configs/experiments/{binding.TAG}/scorer.json')
        _, d0 = storage.table(self.root / 'data/latest_20261021/dataset.csv')
        training = sorted(row['candidate_id'] for row in d0)
        _, new_rows = storage.table(export)
        directory = self.root / f'model_records_{number}'
        directory.mkdir()
        prediction_fields = ['candidate_id', 'sequence', 'pred_gbsa']
        ordered = sorted(self.ctx.R, key=lambda key: self.ctx.by_id[key]['code'])
        for label, role, ids in [('old', 'old_T_D0', training),
                                 ('new', 'new_T_D0_plus_valid_nonR', training + [r['candidate_id'] for r in new_rows])]:
            storage.write(directory / (label + '_model.json'), {
                'status': 'FROZEN', 'role': role, 'model_id': 'CPU_RECORD_ONLY_' + label,
                'dataset_id': 'fad_latest_20261021', 'target': 'gbsa',
                'frozen_at': datetime.now(timezone.utc).isoformat(),
                'scorer_identity': scorer, 'training_candidate_ids': ids})
            predictions = [{'candidate_id': key, 'sequence': self.ctx.by_id[key]['sequence'],
                            'pred_gbsa': self.ctx.by_id[key]['pred_gbsa'] if label == 'old'
                            else str(float(self.ctx.by_id[key]['pred_gbsa']) - .1)} for key in ordered]
            storage.write_csv(directory / (label + '_R.csv'), predictions, prediction_fields)
        request = {'batch_id': binding.TAG, 'freeze_reason': 'CPU fixture only; no model execution',
                   'nonR_export': str(export),
                   'old_model': {'model_record': str(directory / 'old_model.json'),
                                 'R_predictions': str(directory / 'old_R.csv')},
                   'new_model': {'model_record': str(directory / 'new_model.json'),
                                 'R_predictions': str(directory / 'new_R.csv')}}
        path = self.root / f'freeze_request_{number}.json'
        storage.write(path, request)
        return path, request

    def test_partial_returns_sealed_and_exported_by_frozen_R(self):
        r = self.record(self.r[0], gbsa='-887.4321')
        r['R_external_holdout'] = 'False'
        receipt = self.invoke('receive', '--input', self.input([r, self.record(self.nonr[0])]))
        self.assertEqual(receipt['received_rows'], 2)
        self.assertEqual(receipt['R_rows_sealed'], 1)
        self.assertNotIn('-887.4321', json.dumps(receipt))
        sealed = storage.read(self.ctx.store / 'sealed_R/current.json')
        self.assertEqual(sealed[self.r[0]]['R_external_holdout'], 'True')
        output = self.root / 'training_nonR.csv'
        self.invoke('export-nonr', '--output', output)
        _, records = storage.table(output)
        self.assertEqual([r['candidate_id'] for r in records], [self.nonr[0]])
        public = [self.ctx.store / 'state.json'] + list((self.ctx.store / 'receipts').glob('*'))
        public += list((self.ctx.store / 'nonR').glob('*')) + [output]
        self.assertTrue(all('-887.4321' not in p.read_text(encoding='utf-8-sig') for p in public))

    def test_reject_duplicate_unknown_sequence_and_protocol(self):
        original = self.record(self.nonr[0])
        self.expect_error([original, original], 'DUPLICATE_CANDIDATE_ID')
        cases = [('candidate_id', 'UNKNOWN', 'UNKNOWN_CANDIDATE_ID'),
                 ('sequence', 'A' * 149, 'FULL_SEQUENCE_MISMATCH'),
                 ('protocol_id', 'WRONG_PROTOCOL', 'PROTOCOL_ID_MISMATCH'),
                 ('batch_id', 'WRONG_BATCH', 'BATCH_ID_MISMATCH')]
        for field, value, code in cases:
            with self.subTest(field=field):
                bad = dict(original)
                bad[field] = value
                self.expect_error([bad], code)

    def test_pass_must_be_finite_and_fail_never_zero_filled(self):
        for value in ('', 'NaN', 'inf', '-inf'):
            self.expect_error([self.record(self.r[0], gbsa=value)], 'PASS_REQUIRES_FINITE_TRUE_GBSA')
        self.expect_error([self.record(self.nonr[0], 'fail', '0', 'MMGBSA_FAILED')], 'FAIL_GBSA_MUST_BE_EMPTY')
        self.expect_error([self.record(self.nonr[0], 'fail', '', '')], 'FAIL_REQUIRES_REASON_AND_QC_FAIL')
        self.expect_error([self.record(self.nonr[0], 'pending', '0')], 'PENDING_CANNOT_CONTAIN_OUTCOME')
        intake.receive(self.root, self.input([self.record(self.nonr[0], gbsa='0')]))
        self.assertEqual(storage.read(self.ctx.store / 'nonR/current.json')[self.nonr[0]]['gbsa'], '0')

    def test_failed_row_kept_and_pending_does_not_erase_it(self):
        intake.receive(self.root, self.input([self.record(self.nonr[0], 'fail', '', 'MMGBSA_NO_OUTPUT')]))
        pending = self.record(self.nonr[0], 'pending', '')
        receipt = intake.receive(self.root, self.input([pending, self.record(self.nonr[1])]))
        self.assertEqual(receipt['received_total'], 2)
        current = storage.read(self.ctx.store / 'nonR/current.json')
        self.assertEqual(current[self.nonr[0]]['failure_reason'], 'MMGBSA_NO_OUTPUT')
        self.assertEqual(current[self.nonr[0]]['gbsa'], '')
        target = self.root / 'nonR.csv'
        intake.export_non_r(self.root, target)
        self.assertEqual([r['candidate_id'] for r in storage.table(target)[1]], [self.nonr[1]])

    def test_result_revision_preserves_previous_failure_and_requires_reason(self):
        intake.receive(self.root, self.input([self.record(self.nonr[0], 'fail', '', 'JOB_FAILED')]))
        self.expect_error([self.record(self.nonr[0])], 'ALREADY_RETURNED_USE_EXPLICIT_REVISION')
        correction = self.record(self.nonr[0], gbsa='-52.75')
        correction.update(result_revision='2', supersedes_revision='1')
        self.expect_error([correction], 'CORRECTION_REQUIRES_NEXT_REVISION_AND_REASON')
        correction['revision_reason'] = 'Recalculation of the same candidate after job failure'
        intake.receive(self.root, self.input([correction]))
        events = [json.loads(x) for x in (self.ctx.store / 'nonR/events.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]['record']['measurement_status'], 'fail')
        self.assertEqual(events[1]['record']['result_revision'], 2)
        self.assertEqual(storage.read(self.ctx.store / 'state.json')['received_total'], 1)

    def test_R_only_return_locks_protocol_and_no_truth_in_errors(self):
        intake.receive(self.root, self.input([self.record(self.r[0], 'fail', '', 'R_PRIVATE_REASON_887')]))
        old = (self.ctx.cp / 'protocol_binding.json').read_bytes()
        with self.assertRaises(ValueError):
            binding.bind_protocol(self.root, binding.TAG, 'CPU_ANOTHER_PROTOCOL')
        self.assertEqual(old, (self.ctx.cp / 'protocol_binding.json').read_bytes())
        public = list((self.ctx.store / 'receipts').glob('*')) + [self.ctx.store / 'state.json']
        self.assertTrue(all('R_PRIVATE_REASON_887' not in p.read_text(encoding='utf-8') for p in public))
        bad = self.record(self.r[1], gbsa='R_PRIVATE_NON_NUMERIC_887')
        with patch.object(cli, 'ROOT', self.root), patch.object(sys, 'argv', ['cli', 'receive', '--input', str(self.input([bad]))]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = cli.main()
        self.assertEqual(code, 2)
        self.assertNotIn('R_PRIVATE', output.getvalue())

    def test_invalid_batch_commits_nothing(self):
        bad = self.record(self.r[0], gbsa='R_PRIVATE_INVALID')
        self.expect_error([self.record(self.nonr[0]), bad], 'PASS_REQUIRES_FINITE_TRUE_GBSA')
        self.assertEqual(storage.read(self.ctx.store / 'state.json')['received_total'], 0)

    def test_pending_protocol_cannot_receive(self):
        self.expect_error([self.record(self.nonr[0])], 'REAL_APPROVED_PROTOCOL_REQUIRED')

    def test_invalid_revision_chain_and_QC_are_rejected(self):
        bad = self.record(self.nonr[0])
        bad['QC'] = 'fail'
        self.expect_error([bad], 'PASS_QC_OR_FAILURE_REASON_INVALID')
        bad = self.record(self.nonr[0])
        bad['result_revision'] = '2'
        self.expect_error([bad], 'INITIAL_RESULT_REQUIRES_REVISION_1')
        intake.receive(self.root, self.input([self.record(self.nonr[0])]))
        for revision, supersedes in [('3', '1'), ('2', '0')]:
            bad = self.record(self.nonr[0])
            bad.update(result_revision=revision, supersedes_revision=supersedes, revision_reason='CPU correction')
            self.expect_error([bad], 'CORRECTION_REQUIRES_NEXT_REVISION_AND_REASON')

    def test_freeze_records_reject_columns_that_could_contain_R_truth(self):
        request, content = self.make_freeze()
        path = Path(content['old_model']['R_predictions'])
        fields, records = storage.table(path)
        fields.append('gbsa')
        for row in records:
            row['gbsa'] = '-887.4321'
        storage.write_csv(path, records, fields)
        with self.assertRaisesRegex(storage.ReturnError, 'R_PREDICTION_FIELDS_INVALID'):
            evaluation.freeze_evaluation(self.root, request)
        self.assertFalse((self.ctx.store / 'evaluation_freeze.json').exists())
        for row in records:
            del row['gbsa']
        storage.write_csv(path, records, fields[:-1])
        model_path = Path(content['new_model']['model_record'])
        model = storage.read(model_path)
        model['R_truth'] = '-887.4321'
        storage.write(model_path, model)
        with self.assertRaisesRegex(storage.ReturnError, 'MODEL_FREEZE_FIELDS_INVALID'):
            evaluation.freeze_evaluation(self.root, request)

    def test_export_and_freeze_do_not_open_sealed_R_values(self):
        intake.receive(self.root, self.input([self.record(self.nonr[0]), self.record(self.r[0], gbsa='-887.4321')]))
        sealed = self.ctx.store / 'sealed_R/current.json'
        sealed.write_text('INTENTIONALLY_UNREADABLE_PRIVATE_R_FILE', encoding='utf-8')
        request, _ = self.make_freeze()
        result = evaluation.freeze_evaluation(self.root, request)
        self.assertFalse(result['R_labels_read'])
        self.assertEqual(result['nonR_training_rows'], 1)

    def test_reveal_requires_model_records_predictions_and_complete_returns(self):
        target = self.root / 'R_release.csv'
        with self.assertRaisesRegex(storage.ReturnError, 'BOTH_MODEL'):
            evaluation.reveal_r(self.root, 'freeze_000001', target)
        intake.receive(self.root, self.input([self.record(self.nonr[0]), self.record(self.r[0])]))
        request, _ = self.make_freeze()
        freeze = evaluation.freeze_evaluation(self.root, request)
        with self.assertRaisesRegex(storage.ReturnError, 'ALL_RETURNS'):
            evaluation.reveal_r(self.root, freeze['freeze_id'], target)
        self.assertFalse(target.exists())

    def test_invalid_training_R_membership_or_old_predictions_blocks_freeze(self):
        request, content = self.make_freeze()
        path = Path(content['new_model']['model_record'])
        data = storage.read(path)
        data['training_candidate_ids'].append(self.r[0])
        storage.write(path, data)
        with self.assertRaisesRegex(storage.ReturnError, 'MODEL_FREEZE_RECORD_INVALID'):
            evaluation.freeze_evaluation(self.root, request)
        self.assertFalse((self.ctx.store / 'evaluation_freeze.json').exists())
        data['training_candidate_ids'].pop()
        storage.write(path, data)
        old_predictions = Path(content['old_model']['R_predictions'])
        fields, records = storage.table(old_predictions)
        records[0]['pred_gbsa'] = '-887.4321'
        storage.write_csv(old_predictions, records, fields)
        with self.assertRaisesRegex(storage.ReturnError, 'OLD_R_PREDICTION_DIFFERS'):
            evaluation.freeze_evaluation(self.root, request)

    def test_training_revision_invalidates_saved_evaluation_gate(self):
        intake.receive(self.root, self.input([self.record(self.nonr[0])]))
        request, _ = self.make_freeze()
        freeze = evaluation.freeze_evaluation(self.root, request)
        row = self.record(self.nonr[0], gbsa='-56.25')
        row.update(result_revision='2', supersedes_revision='1', revision_reason='Corrected extraction')
        intake.receive(self.root, self.input([row]))
        with self.assertRaisesRegex(storage.ReturnError, 'NONR_TRAINING_CHANGED'):
            evaluation.reveal_r(self.root, freeze['freeze_id'], self.root / 'R.csv')

    def test_explicit_reveal_in_fixture_after_both_models_frozen(self):
        records = [self.record(key, gbsa='-887.4321' if key in self.ctx.R else '-54.123') for key in self.ctx.by_id]
        intake.receive(self.root, self.input(records))
        request, _ = self.make_freeze()
        freeze = self.invoke('freeze-evaluation', '--record', request)
        target = self.root / 'controlled_R_release.csv'
        result = self.invoke('reveal-r', '--freeze-id', freeze['freeze_id'], '--output', target)
        self.assertEqual(result['rows'], 100)
        _, released = storage.table(target)
        self.assertEqual({r['candidate_id'] for r in released}, self.ctx.R)
        self.assertTrue(all(r['gbsa'] == '-887.4321' for r in released))
        self.assertEqual(evaluation.reveal_r(self.root, freeze['freeze_id'], target)['status'], 'ALREADY_REVEALED')
        with self.assertRaisesRegex(storage.ReturnError, 'RETURN_SERIES_ALREADY_REVEALED'):
            intake.receive(self.root, self.input([self.record(self.nonr[0])]))
        with self.assertRaisesRegex(storage.ReturnError, 'CANNOT_CHANGE_MODELS_AFTER_R_REVEAL'):
            evaluation.freeze_evaluation(self.root, request)
        self.assertFalse((self.ctx.run / 'DONE').exists())


if __name__ == '__main__':
    import psutil
    start = time.time()
    cpu = time.process_time()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LabelReturnTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    modules = [name for name in sys.modules if name in ('torch', 'tabicl')]
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    report = {'status': 'PASS' if result.wasSuccessful() and not modules else 'FAILED',
              'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
              'test_body_wall_seconds': time.time() - start, 'test_body_CPU_seconds': time.process_time() - cpu,
              'process_start_to_receipt_wall_seconds': time.time() - psutil.Process().create_time(),
              'self_CPU_seconds_through_receipt': time.process_time(),
              'fixture_root': str(LabelReturnTest.base), 'model_modules_loaded': modules,
              'model_calls_added': 0, 'real_measurement_ingest': 0, 'real_R_reveal': 0}
    path = EVIDENCE / ('cpu_tests_' + str(time.time_ns()) + '.json')
    storage.write(path, report)
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report['status'] == 'PASS' else 1)
