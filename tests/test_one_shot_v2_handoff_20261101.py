"""Isolated CPU contracts for the selected v2 batch and sealed R100."""
import contextlib
from datetime import datetime, timezone
import importlib.util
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
from scripts.reproduction.one_shot_1000_v2_handoff_20261101 import binding, storage, intake, evaluation, cli


class V2HandoffTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ROOT / 'evidence' / ('v2cpu_' + str(time.time_ns())[-9:])
        cls.base.mkdir()

    def setUp(self):
        names = sorted(n for n in dir(type(self)) if n.startswith('test_'))
        self.root = self.base / f'{names.index(self._testMethodName):02d}'
        paths = list(binding.FROZEN_FILES) + [f'runs/{binding.TAG}/{name}' for name in ['PARKED', 'checkpoints/PARKED', 'checkpoints/state.json']]
        paths += ['data/active_dataset.json', 'data/registry.csv', 'data/latest_20261021/dataset.csv',
                  'data/latest_20261021/reference.json',
                  'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv',
                  'reports/one_shot_1000_design_v1_20261030/R100_frozen.json']
        for relative in dict.fromkeys(paths):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        storage.prepare(self.root)
        if self._testMethodName != 'test_pending_protocol_blocks_returns':
            binding.bind_protocol(self.root, 'CPU_V2_PROTOCOL', self.spec())
        self.ctx = storage.Context(self.root)
        storage.write(self.root / 'fixture_case.json', {'test': self._testMethodName,
                      'isolation': 'CPU_ONLY_NO_REAL_BATCH_MUTATION'})
        self.r = sorted(self.ctx.R)
        self.nonr = sorted(set(self.ctx.by_id) - self.ctx.R)
        self.number = 0

    def spec(self, protocol='CPU_V2_PROTOCOL'):
        result = {k: 'CPU_ISOLATED_FIXTURE_ONLY' for k in binding.SPEC_FIELDS}
        result.update(protocol_id=protocol, approval_status='APPROVED', target='gbsa', direction='minimize')
        return result

    def row(self, key, status='pass', gbsa='-54.123', reason=''):
        row = {k: '' for k in storage.FIELDS}
        row.update(batch_id=binding.TAG, candidate_id=key, sequence=self.ctx.by_id[key]['sequence'],
                   protocol_id=self.ctx.protocol, measurement_status=status, gbsa=gbsa,
                   QC=status if status != 'pending' else '', failure_reason=reason,
                   result_revision='1', job_id='CPU_JOB', conformation_id='CPU_CONF', calculation_seed='7',
                   R_external_holdout=str(key in self.ctx.R))
        return row

    def input(self, records):
        self.number += 1
        path = self.root / f'input_{self.number}.csv'
        storage.write_csv(path, records)
        return path

    def snapshot(self):
        return {p.relative_to(self.ctx.store).as_posix(): p.read_bytes() for p in self.ctx.store.rglob('*') if p.is_file()}

    def reject(self, records, code):
        before = self.snapshot()
        with self.assertRaises(storage.ReturnError) as caught:
            intake.receive(self.root, self.input(records))
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(before, self.snapshot())

    def invoke(self, *args, expected=0):
        output = io.StringIO()
        with patch.object(cli, 'ROOT', self.root), patch.object(sys, 'argv', ['cli', *map(str, args)]), contextlib.redirect_stdout(output):
            code = cli.main()
        self.assertEqual(code, expected, output.getvalue())
        return json.loads(output.getvalue())

    def freeze_request(self):
        directory = self.root / ('models_' + str(time.time_ns()))
        directory.mkdir()
        export = directory / 'nonR.csv'
        intake.export_non_r(self.root, export)
        snapshot = storage.table(export)[1]
        old_ids = sorted(row['candidate_id'] for row in storage.table(self.root / 'data/latest_20261021/dataset.csv')[1])
        ordered = sorted(self.ctx.R, key=lambda key: self.ctx.by_id[key]['code'])
        contract = {'query_set': 'R100_only', 'ordering': 'ACGU_12_code', 'max_batch_rows': 256, 'candidate_ids': ordered}
        request = {'batch_id': binding.TAG, 'freeze_reason': 'CPU_ONLY_NO_MODEL_EXECUTION', 'nonR_export': str(export)}
        for name, role, ids, labels in [('old', 'old_T_D0', old_ids, []),
                                      ('new', 'new_T_D0_plus_valid_nonR', sorted(old_ids + [r['candidate_id'] for r in snapshot]), snapshot)]:
            model = dict(status='FROZEN', role=role, model_id='CPU_RECORD_' + name,
                         dataset_id='fad_latest_20261021', target='gbsa', frozen_at=datetime.now(timezone.utc).isoformat(),
                         scorer_identity=storage.read(self.root / f'configs/experiments/{binding.TAG}/scorer.json'),
                         training_candidate_ids=ids, base_data_sha256=self.ctx.identity['data_sha256'], seed=20261030,
                         query_contract=contract, nonR_training_rows=labels)
            storage.write(directory / (name + '.json'), model)
            predictions = [{'candidate_id': key, 'sequence': self.ctx.by_id[key]['sequence'],
                            'pred_gbsa': -50 + i * .001 + (0 if name == 'old' else .01)} for i, key in enumerate(ordered)]
            storage.write_csv(directory / (name + '.csv'), predictions, ['candidate_id', 'sequence', 'pred_gbsa'])
            request[name + '_model'] = {'model_record': str(directory / (name + '.json')), 'R_predictions': str(directory / (name + '.csv'))}
        path = directory / 'request.json'
        storage.write(path, request)
        return path, request

    def test_final_main_identity_and_v1_R_retained(self):
        self.assertEqual(len(self.ctx.by_id), 1000)
        self.assertEqual(len(self.ctx.R), 100)
        self.assertEqual((self.root / binding.FINAL_CSV).read_bytes(), (self.ctx.out / 'main/candidates_1000.csv').read_bytes())
        old = {r['candidate_id']: r['sequence'] for r in storage.table(self.root / 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv')[1]}
        self.assertTrue(all(self.ctx.by_id[key]['sequence'] == old[key] for key in self.ctx.R))

    def test_prepare_and_same_protocol_are_idempotent(self):
        before = (self.ctx.cp / 'protocol_binding.json').read_bytes()
        packet = self.ctx.cp / self.ctx.binding['handoff_directory']
        template = (packet / 'labels_return_template.csv').read_bytes()
        storage.prepare(self.root)
        result = binding.bind_protocol(self.root, self.ctx.protocol, self.spec())
        self.assertFalse(result['changed'])
        self.assertEqual(before, (self.ctx.cp / 'protocol_binding.json').read_bytes())
        self.assertEqual(template, (packet / 'labels_return_template.csv').read_bytes())

    def test_binding_versions_preserve_initial_and_frozen_sources(self):
        initial = self.ctx.cp / 'protocol_handoffs_v2/revision_0000/labels_return_template.csv'
        before = initial.read_bytes()
        result = binding.bind_protocol(self.root, 'CPU_SECOND', self.spec('CPU_SECOND'))
        self.assertEqual(result['revision'], 2)
        self.assertEqual(storage.read(self.ctx.store / 'state.json')['protocol_id'], 'CPU_SECOND')
        self.assertEqual(before, initial.read_bytes())
        fields, records = storage.table(self.ctx.cp / result['handoff_directory'] / 'labels_return_template.csv')
        self.assertEqual(fields, list(storage.FIELDS))
        self.assertTrue(all(r['protocol_id'] == 'CPU_SECOND' and not r['gbsa'] for r in records))
        binding.require_frozen(self.root, self.ctx.cp)

    def test_incomplete_or_reused_protocol_spec_rejected(self):
        for spec in [{}, dict(self.spec('CPU_SECOND'), units=''), dict(self.spec('CPU_SECOND'), approval_status='PENDING')]:
            with self.assertRaisesRegex(storage.ReturnError, 'APPROVED_COMPLETE'):
                binding.bind_protocol(self.root, 'CPU_SECOND', spec)
        with self.assertRaisesRegex(storage.ReturnError, 'REUSED_WITH_DIFFERENT'):
            binding.bind_protocol(self.root, self.ctx.protocol, dict(self.spec(), units='CHANGED'))
        with self.assertRaisesRegex(storage.ReturnError, 'KNOWN_PROTOCOL'):
            binding.bind_protocol(self.root, binding.PENDING)

    def test_pending_protocol_blocks_returns(self):
        self.reject([self.row(self.nonr[0])], 'REAL_APPROVED_PROTOCOL_REQUIRED')

    def test_duplicate_unknown_sequence_protocol_and_batch_rejected(self):
        row = self.row(self.nonr[0])
        self.reject([row, row], 'DUPLICATE_CANDIDATE_ID')
        for field, value, code in [('candidate_id', 'UNKNOWN', 'UNKNOWN_CANDIDATE_ID'),
                                    ('sequence', 'A'*149, 'FULL_SEQUENCE_MISMATCH'),
                                    ('protocol_id', 'WRONG', 'PROTOCOL_ID_MISMATCH'),
                                    ('batch_id', 'WRONG', 'BATCH_ID_MISMATCH')]:
            self.reject([dict(row, **{field: value})], code)

    def test_nonfinite_and_failed_placeholders_rejected(self):
        for value in ['', 'NaN', 'inf', '-inf']:
            self.reject([self.row(self.r[0], gbsa=value)], 'PASS_REQUIRES_FINITE_TRUE_GBSA')
        self.reject([self.row(self.nonr[0], 'fail', '0', 'FAILED')], 'FAIL_GBSA_MUST_BE_EMPTY')
        self.reject([self.row(self.nonr[0], 'fail', '', '')], 'FAIL_REQUIRES_REASON_AND_QC_FAIL')
        self.reject([self.row(self.nonr[0], 'pending', '0')], 'PENDING_CANNOT_CONTAIN_OUTCOME')
        intake.receive(self.root, self.input([self.row(self.nonr[0], gbsa='0')]))
        self.assertEqual(storage.read(self.ctx.store / 'nonR/current.json')[self.nonr[0]]['gbsa'], '0')

    def test_partial_R_spoof_flag_and_public_privacy(self):
        row = self.row(self.r[0], gbsa='-887.4321')
        row['R_external_holdout'] = 'False'
        receipt = self.invoke('receive', '--input', self.input([row, self.row(self.nonr[0])]))
        self.assertEqual(receipt['R_rows_sealed'], 1)
        self.assertNotIn('887.4321', json.dumps(receipt))
        output = self.root / 'nonR.csv'
        self.invoke('export-nonr', '--output', output)
        self.assertEqual([r['candidate_id'] for r in storage.table(output)[1]], [self.nonr[0]])
        public = list((self.ctx.store / 'nonR').glob('*')) + list((self.ctx.store / 'receipts').glob('*')) + [self.ctx.store / 'state.json', output]
        self.assertTrue(all('887.4321' not in p.read_text(encoding='utf-8-sig') for p in public))

    def test_failure_recalculation_revision_chain(self):
        intake.receive(self.root, self.input([self.row(self.nonr[0], 'fail', '', 'JOB_FAILED')]))
        self.reject([self.row(self.nonr[0])], 'ALREADY_RETURNED_USE_EXPLICIT_REVISION')
        pending = self.row(self.nonr[0], 'pending', '')
        intake.receive(self.root, self.input([pending]))
        corrected = dict(self.row(self.nonr[0]), result_revision='2', supersedes_revision='1')
        self.reject([corrected], 'CORRECTION_REQUIRES_NEXT_REVISION_AND_REASON')
        corrected['revision_reason'] = 'CPU_RECALCULATION'
        intake.receive(self.root, self.input([corrected]))
        events = [json.loads(x) for x in (self.ctx.store / 'nonR/events.jsonl').read_text().splitlines()]
        self.assertEqual(events[0]['record']['failure_reason'], 'JOB_FAILED')
        self.assertEqual(events[1]['record']['result_revision'], 2)
        self.assertEqual(storage.read(self.ctx.store / 'state.json')['received_total'], 1)

    def test_R_failure_locks_rebinding_without_reason_leak(self):
        receipt = intake.receive(self.root, self.input([self.row(self.r[0], 'fail', '', 'PRIVATE_R_FAILURE_887')]))
        self.assertNotIn('PRIVATE', json.dumps(receipt))
        with self.assertRaisesRegex(storage.ReturnError, 'PROTOCOL_LOCKED'):
            binding.bind_protocol(self.root, 'CPU_SECOND', self.spec('CPU_SECOND'))
        self.assertFalse(binding.bind_protocol(self.root, self.ctx.protocol, self.spec())['changed'])
        (self.ctx.store / 'state.json').write_text(json.dumps(dict(self.ctx.public_state(), received_total=0)))
        with self.assertRaisesRegex(storage.ReturnError, 'PROTOCOL_LOCKED'):
            binding.bind_protocol(self.root, 'CPU_SECOND', self.spec('CPU_SECOND'))

    def test_bad_mixed_file_is_atomic_and_errors_redacted(self):
        bad = self.row(self.r[0], gbsa='PRIVATE_R_VALUE_887')
        self.reject([self.row(self.nonr[0]), bad], 'PASS_REQUIRES_FINITE_TRUE_GBSA')
        result = self.invoke('receive', '--input', self.input([bad]), expected=2)
        self.assertNotIn('PRIVATE', json.dumps(result))
        bad = self.row(self.r[0]); bad['job_id'] = None
        with self.assertRaisesRegex(storage.ReturnError, 'FIELDS_MISSING'):
            intake.validate_record(self.ctx, bad, 2, None)

    def test_export_and_freeze_do_not_read_R_store(self):
        intake.receive(self.root, self.input([self.row(self.nonr[0]), self.row(self.r[0], gbsa='-887.4321')]))
        (self.ctx.store / 'sealed_R/current.json').write_text('NOT_PUBLIC_JSON')
        request, _ = self.freeze_request()
        result = evaluation.freeze_evaluation(self.root, request)
        self.assertFalse(result['R_labels_read'])

    def test_old_preview_query_contract_rejected(self):
        request, contents = self.freeze_request()
        model_path = Path(contents['old_model']['model_record'])
        model = storage.read(model_path)
        model['query_contract']['query_set'] = 'mixed_P2_selected_extras_and_R'
        storage.write(model_path, model)
        with self.assertRaisesRegex(storage.ReturnError, 'MODEL_FREEZE_RECORD_INVALID'):
            evaluation.freeze_evaluation(self.root, request)

    def test_extra_truth_columns_wrong_sequences_and_order_block_freeze(self):
        for change in ['extra', 'sequence', 'order', 'nan']:
            request, contents = self.freeze_request()
            path = Path(contents['old_model']['R_predictions'])
            fields, records = storage.table(path)
            if change == 'extra':
                fields.append('gbsa')
                for row in records: row['gbsa'] = '-887.4321'
            elif change == 'sequence': records[0]['sequence'] = 'A'*149
            elif change == 'order': records.reverse()
            else: records[0]['pred_gbsa'] = 'NaN'
            storage.write_csv(path, records, fields)
            with self.assertRaises(storage.ReturnError):
                evaluation.freeze_evaluation(self.root, request)

    def test_model_training_identity_seed_and_labels_checked(self):
        intake.receive(self.root, self.input([self.row(self.nonr[0])]))
        for field, value in [('seed', 42), ('base_data_sha256', 'WRONG'), ('nonR_training_rows', []), ('training_candidate_ids', [self.r[0]])]:
            request, contents = self.freeze_request()
            path = Path(contents['new_model']['model_record'])
            model = storage.read(path); model[field] = value; storage.write(path, model)
            with self.assertRaisesRegex(storage.ReturnError, 'MODEL_FREEZE_RECORD_INVALID'):
                evaluation.freeze_evaluation(self.root, request)

    def test_reveal_needs_frozen_models_and_all_results(self):
        with self.assertRaisesRegex(storage.ReturnError, 'BOTH_MODEL'):
            evaluation.reveal_r(self.root, 'freeze_000001', self.root/'R.csv')
        request, _ = self.freeze_request()
        frozen = evaluation.freeze_evaluation(self.root, request)
        with self.assertRaisesRegex(storage.ReturnError, 'ALL_RETURNS'):
            evaluation.reveal_r(self.root, frozen['freeze_id'], self.root/'R.csv')

    def test_nonR_revision_invalidates_old_freeze(self):
        intake.receive(self.root, self.input([self.row(self.nonr[0])]))
        request, _ = self.freeze_request()
        frozen = evaluation.freeze_evaluation(self.root, request)
        corrected = dict(self.row(self.nonr[0], gbsa='-55.99'), result_revision='2', supersedes_revision='1', revision_reason='CPU_CORRECTION')
        intake.receive(self.root, self.input([corrected]))
        with self.assertRaisesRegex(storage.ReturnError, 'NONR_TRAINING_CHANGED'):
            evaluation.reveal_r(self.root, frozen['freeze_id'], self.root/'R.csv')

    def test_controlled_reveal_only_in_isolated_copy(self):
        records = [self.row(key, gbsa='-887.4321' if key in self.ctx.R else '-54.123') for key in self.ctx.by_id]
        intake.receive(self.root, self.input(records))
        request, _ = self.freeze_request()
        frozen = self.invoke('freeze-evaluation', '--record', request)
        output = self.root / 'controlled_R.csv'
        result = self.invoke('reveal-r', '--freeze-id', frozen['freeze_id'], '--output', output)
        self.assertEqual(result['rows'], 100)
        self.assertEqual({r['candidate_id'] for r in storage.table(output)[1]}, self.ctx.R)
        self.assertEqual(evaluation.reveal_r(self.root, frozen['freeze_id'], output)['status'], 'ALREADY_REVEALED')
        with self.assertRaisesRegex(storage.ReturnError, 'ALREADY_REVEALED'):
            intake.receive(self.root, self.input([self.row(self.nonr[0])]))
        with self.assertRaisesRegex(storage.ReturnError, 'AFTER_R_REVEAL'):
            evaluation.freeze_evaluation(self.root, request)
        self.assertTrue((self.ctx.run / 'PARKED').exists())
        self.assertFalse((self.ctx.run / 'DONE').exists())

    def test_final_csv_and_frozen_artifact_changes_rejected(self):
        path = self.root / binding.FINAL_CSV
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(storage.ReturnError, 'FROZEN_GENERATION_ARTIFACT_CHANGED|FINAL_DATASET_CSV'):
            storage.Context(self.root)

    def test_standard_runner_cannot_restart_or_ingest_v2(self):
        spec = importlib.util.spec_from_file_location('runner_for_v2_test', ROOT/'scripts/run_experiment.py')
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        with patch.object(runner, 'PROJECT_ROOT', self.root), patch.object(runner.subprocess, 'run', side_effect=AssertionError('NO_MODEL_SUBPROCESS')):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.resume_run(binding.TAG, 'input.csv', None), 2)
                self.assertEqual(runner.resume_run(binding.TAG, None, 'CPU_NEW'), 2)
                self.assertEqual(runner.resume_run(binding.TAG, None, None), 3)
            with self.assertRaisesRegex(ValueError, 'DEDICATED'):
                runner.pin_protocol(self.ctx.run, 'CPU_NEW')


if __name__ == '__main__':
    import psutil
    start, cpu = time.time(), time.process_time()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(V2HandoffTest))
    modules = [n for n in ('torch', 'tabicl') if n in sys.modules]
    report = {'status': 'PASS' if result.wasSuccessful() and not modules else 'FAILED', 'tests': result.testsRun,
              'failures': len(result.failures), 'errors': len(result.errors), 'fixture_root': str(V2HandoffTest.base),
              'test_body_wall_seconds': time.time()-start, 'test_body_CPU_seconds': time.process_time()-cpu,
              'process_wall_seconds': time.time()-psutil.Process().create_time(), 'process_CPU_seconds': time.process_time(),
              'model_modules_loaded': modules, 'new_model_calls': 0, 'real_label_ingest': 0, 'real_R_reveal': 0}
    storage.write(ROOT/'evidence'/storage.TASK/f'CPU_tests_{time.time_ns()}.json', report)
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report['status'] == 'PASS' else 1)
