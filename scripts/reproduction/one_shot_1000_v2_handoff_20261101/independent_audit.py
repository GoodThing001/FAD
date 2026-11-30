"""Direct file-and-cell audit of real v2 preparation and isolated CPU evidence."""
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TAG = 'one_shot_1000_predict_gain_v2_20261031'
TASK = 'one_shot_1000_v2_handoff_20261101'
FIELDS = ['batch_id', 'candidate_id', 'sequence', 'gbsa', 'measurement_status', 'protocol_id',
          'QC', 'failure_reason', 'job_id', 'conformation_id', 'calculation_seed',
          'result_revision', 'supersedes_revision', 'revision_reason', 'R_external_holdout']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def main():
    start, cpu = time.time(), time.process_time()
    evidence = ROOT / 'evidence' / TASK
    checks = []

    def check(value, label):
        checks.append({'check': label, 'passed': bool(value)})
        if not value:
            raise AssertionError(label)

    try:
        baseline = evidence / 'before'
        index = read(baseline / 'files.json')
        mutable = {'scripts/run_experiment.py', 'data/latest_20261021/README.md',
                   f'runs/{TAG}/PARKED', f'runs/{TAG}/checkpoints/PARKED', f'runs/{TAG}/checkpoints/state.json'}
        unchanged = [relative for relative in index if relative not in mutable]
        check(all((ROOT / relative).read_bytes() == (baseline / index[relative]).read_bytes() for relative in unchanged),
              'v1_v2_frozen_candidates_predictions_selection_source_and_configs_unchanged')
        original_fields, original = table(baseline / index[f'reports/{TAG}/main/candidates_1000.csv'])
        final = ROOT / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv'
        check(final.read_bytes() == (baseline / index[f'reports/{TAG}/main/candidates_1000.csv']).read_bytes(),
              'selected_dataset_CSV_exactly_original_v2_main')
        r_identity = {r['candidate_id']: r['Sequence'] for r in original if r['R_external_holdout'] == 'True'}
        nonr_ids = {r['candidate_id'] for r in original if r['R_external_holdout'] == 'False'}
        check(len(original) == 1000 and len(r_identity) == 100 and len(nonr_ids) == 900, '1000_main_900_training_100_R')
        old = {r['candidate_id']: r['sequence'] for r in table(ROOT / 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv')[1]
               if r['R_external_holdout'] == 'True'}
        check(r_identity == old, 'original_v1_R_IDs_and_full_sequences_retained')
        run = ROOT / 'runs' / TAG
        cp = run / 'checkpoints'
        binding = read(cp / 'protocol_binding.json')
        check(binding['protocol_id'] == 'PENDING_PROTOCOL' and binding['approved_protocols'] == []
              and binding['protocol_specification'] is None and binding['revision'] == 0, 'real_protocol_remains_unknown')
        packet = cp / binding['handoff_directory']
        fields, candidates = table(packet / 'candidates_1000.csv')
        check(fields == original_fields and candidates == original, 'current_revision_preserves_all_candidate_cells')
        template_fields, template = table(packet / 'labels_return_template.csv')
        check(template_fields == FIELDS and len(template) == 1000, 'return_template_has_failure_reason_and_revision_fields')
        check(all(row['candidate_id'] == source['candidate_id'] and row['sequence'] == source['Sequence']
                  and row['R_external_holdout'] == source['R_external_holdout'] and row['batch_id'] == TAG
                  and row['gbsa'] == '' and row['QC'] == '' and row['failure_reason'] == ''
                  and row['measurement_status'] == 'pending' and row['protocol_id'] == 'PENDING_PROTOCOL'
                  and row['result_revision'] == '1' for row, source in zip(template, original)), 'template_ID_sequence_R_and_empty_truth_directly_checked')
        for name in ['candidates_1000.fasta', 'measurement_order.csv', 'family_annotations.csv', 'R100_frozen.json']:
            check((packet / name).read_bytes() == (baseline / index[f'reports/{TAG}/main/{name}']).read_bytes(),
                  'packet_preserves_' + name)
        source_manifest = read(baseline / index[f'reports/{TAG}/main/manifest.json'])
        expected_manifest = dict(source_manifest, protocol_id='PENDING_PROTOCOL', protocol_binding='VERSIONED_V2_HANDOFF', binding_revision=0)
        check(read(packet / 'manifest.json') == expected_manifest, 'manifest_changes_only_protocol_metadata')
        for name, saved in [('PARKED', 'run_PARKED'), ('checkpoints/PARKED', 'checkpoint_PARKED'), ('checkpoints/state.json', 'state.json')]:
            check((cp / 'protocol_initial_state_v2' / saved).read_bytes() == (baseline / index[f'runs/{TAG}/{name}']).read_bytes(),
                  'original_generation_state_preserved_' + saved)
        store = cp / 'label_returns_v2'
        state = read(store / 'state.json')
        check(state['received_total'] == state['nonR_received'] == state['R_sealed_received'] == 0
              and state['pending_total'] == 1000 and state['protocol_id'] == 'PENDING_PROTOCOL', 'real_return_state_is_empty')
        check(not (store / 'R_revealed.json').exists() and not (store / 'evaluation_freeze.json').exists(), 'no_real_R_reveal_or_model_freeze')
        check(all(not (store / group / 'events.jsonl').exists() and (store / group / 'current.json').stat().st_size <= 5
                  for group in ['nonR', 'sealed_R']), 'no_CPU_fixture_outcomes_in_real_stores')
        check((run / 'PARKED').exists() and not (run / 'DONE').exists()
              and read(cp / 'state.json')['status'] == 'awaiting_labels', 'real_batch_stays_PARKED')
        check((ROOT / 'runs' / TASK / 'DONE').exists(), 'CPU_interface_preparation_completed_via_standard_runner')
        latest = sorted(evidence.glob('CPU_tests_*.json'))[-1]
        tests = read(latest)
        check(tests['status'] == 'PASS' and tests['tests'] == 20 and not tests['model_modules_loaded'], 'current_v2_CPU_contracts_passed_without_models')
        fixtures = Path(tests['fixture_root'])
        cases = {read(p / 'fixture_case.json')['test']: p for p in fixtures.iterdir() if p.is_dir()}
        check(len(cases) == 20, 'all_CPU_cases_have_separate_roots')

        def fixture_store(name):
            return cases[name] / 'runs' / TAG / 'checkpoints/label_returns_v2'

        partial = fixture_store('test_partial_R_spoof_flag_and_public_privacy')
        private = read(partial / 'sealed_R/current.json')
        public = read(partial / 'nonR/current.json')
        check(set(private) <= set(r_identity) and len(private) == 1 and set(public) <= nonr_ids and len(public) == 1,
              'fixture_R_split_independently_matches_original_R_list')
        partial_export = table(cases['test_partial_R_spoof_flag_and_public_privacy'] / 'nonR.csv')[1]
        check({r['candidate_id'] for r in partial_export} == set(public), 'fixture_training_export_excludes_R')
        private_text = next(iter(private.values()))['gbsa']
        public_files = [partial / 'state.json'] + list((partial / 'receipts').glob('*.json')) + list((partial / 'nonR').glob('*'))
        check(all(private_text not in p.read_text(encoding='utf-8-sig') for p in public_files), 'fixture_public_files_do_not_disclose_R_truth')
        atomic = fixture_store('test_bad_mixed_file_is_atomic_and_errors_redacted')
        check(read(atomic / 'state.json')['received_total'] == 0
              and read(atomic / 'nonR/current.json') == {} and read(atomic / 'sealed_R/current.json') == {}, 'invalid_mixed_batch_has_no_partial_commit')
        revisions = fixture_store('test_failure_recalculation_revision_chain')
        events = [json.loads(line)['record'] for line in (revisions / 'nonR/events.jsonl').read_text().splitlines()]
        check(len(events) == 2 and events[0]['measurement_status'] == 'fail' and events[0]['gbsa'] == ''
              and events[1]['result_revision'] == 2 and events[1]['supersedes_revision'] == 1
              and events[1]['candidate_id'] == events[0]['candidate_id'], 'failure_identity_and_revision_history_retained')
        revealed_case = cases['test_controlled_reveal_only_in_isolated_copy']
        revealed = fixture_store('test_controlled_reveal_only_in_isolated_copy')
        gate = read(revealed / 'evaluation_freezes/freeze_000001/freeze_record.json')
        old_model, new_model = gate['old_model_record'], gate['new_model_record']
        d0_ids = {r['candidate_id'] for r in table(ROOT / 'data/latest_20261021/dataset.csv')[1]}
        check(old_model['training_candidate_ids'] == sorted(d0_ids)
              and new_model['training_candidate_ids'] == sorted(d0_ids | nonr_ids)
              and not set(new_model['training_candidate_ids']) & set(r_identity), 'fixture_model_training_contains_D0_and_only_nonR')
        check(old_model['query_contract'] == new_model['query_contract']
              and old_model['query_contract']['query_set'] == 'R100_only'
              and set(old_model['query_contract']['candidate_ids']) == set(r_identity), 'both_model_records_require_common_R_only_query')
        released = table(revealed_case / 'controlled_R.csv')[1]
        check({r['candidate_id']: r['sequence'] for r in released} == r_identity, 'controlled_reveal_export_is_exact_R100_in_fixture')
        poisoned = fixture_store('test_export_and_freeze_do_not_read_R_store')
        check((poisoned / 'sealed_R/current.json').read_text() == 'NOT_PUBLIC_JSON'
              and (poisoned / 'evaluation_freeze.json').exists(), 'freeze_and_training_export_succeed_without_opening_R_store')
        versioned = cases['test_binding_versions_preserve_initial_and_frozen_sources'] / 'runs' / TAG / 'checkpoints'
        check(read(versioned / 'protocol_binding.json')['revision'] == 2
              and all(r['protocol_id'] == 'PENDING_PROTOCOL' for r in table(versioned / 'protocol_handoffs_v2/revision_0000/labels_return_template.csv')[1]),
              'protocol_revision_0000_retained_after_fixture_rebinding')
        regression = read(sorted(evidence.glob('v1_regression_*.json'))[-1])
        check(regression['status'] == 'PASS' and regression['tests'] == 13, 'v1_runner_regression_passed')
        result = {'status': 'PASS_INDEPENDENT_V2_HANDOFF_AUDIT', 'checks': checks,
                  'unchanged_baseline_files': len(unchanged), 'main_rows': 1000, 'R_count': 100,
                  'CPU_tests': 20, 'v1_regression_tests': 13, 'new_model_calls': 0,
                  'real_measurement_submissions': 0, 'real_label_ingest': 0, 'real_R_reveal': 0,
                  'protocol_id': 'PENDING_PROTOCOL', 'run_marker': 'PARKED'}
    except Exception as exc:
        result = {'status': 'FAILED_INDEPENDENT_V2_HANDOFF_AUDIT', 'checks': checks,
                  'error_type': type(exc).__name__, 'error': str(exc), 'new_model_calls': 0}
    result.update(wall_seconds=time.time()-start, CPU_seconds=time.process_time()-cpu)
    path = evidence / f'independent_audit_{time.time_ns()}.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'checks'}, ensure_ascii=False))
    return 0 if result['status'].startswith('PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())
