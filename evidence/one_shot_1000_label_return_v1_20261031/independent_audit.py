"""Independent audit of handoff templates and isolated CPU return artifacts."""
import ast
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TAG = 'one_shot_1000_design_v1_20261030'
TASK = 'one_shot_1000_label_return_v1_20261031'
DEST = Path(__file__).resolve().parent
CHECKS = []


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames), list(reader)


def check(name, result):
    CHECKS.append({'check': name, 'pass': bool(result)})


def events(path):
    return [json.loads(line)['record'] for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def main():
    import psutil
    started = time.time()
    cpu = time.process_time()
    out = ROOT / 'reports' / TAG
    _, candidates = rows(out / 'candidates_1000.csv')
    by_id = {r['candidate_id']: r for r in candidates}
    r_codes = set(read(out / 'R100_frozen.json')['draw_order'])
    R = {r['candidate_id'] for r in candidates if r['code'] in r_codes}
    check('original_1000_candidate_and_R_identity', len(by_id) == 1000 and len(R) == 100
          and all((r['R_external_holdout'] == 'True') == (r['candidate_id'] in R) for r in candidates))
    for before in (DEST / 'frozen_before').iterdir():
        check('original_bytes_preserved_' + before.name, before.read_bytes() == (out / before.name).read_bytes())
    run = ROOT / 'runs' / TAG
    cp = run / 'checkpoints'
    bound = read(cp / 'protocol_binding.json')
    packet = cp / bound['handoff_directory']
    check('actual_binding_remains_pending_revision0', bound['protocol_id'] == 'PENDING_PROTOCOL'
          and bound['approved_protocols'] == [] and bound['revision'] == 0)
    for path, before_name in ((run / 'PARKED', 'run_PARKED'),
                              (cp / 'PARKED', 'checkpoint_PARKED'), (cp / 'state.json', 'state.json')):
        check('original_parked_state_' + before_name, path.read_bytes() == (cp / 'protocol_initial_state' / before_name).read_bytes())
    check('old_template_has_no_new_columns', 'failure_reason' not in rows(packet / 'labels_return_template.csv')[0])
    prepared = ROOT / 'reports' / TASK / 'revision_0000'
    fields, template = rows(prepared / 'labels_return_template_v1.csv')
    required = {'batch_id', 'candidate_id', 'sequence', 'gbsa', 'measurement_status',
                'protocol_id', 'QC', 'failure_reason', 'job_id', 'conformation_id',
                'calculation_seed', 'result_revision', 'supersedes_revision',
                'revision_reason', 'R_external_holdout'}
    check('new_template_fields_and_1000_frozen_rows', set(fields) == required and len(fields) == len(required)
          and len(template) == 1000 and [r['candidate_id'] for r in template] == [r['candidate_id'] for r in candidates])
    check('blank_true_labels_failure_reasons_and_revisions', all(
        r['sequence'] == by_id[r['candidate_id']]['sequence'] and r['batch_id'] == TAG
        and r['protocol_id'] == 'PENDING_PROTOCOL' and r['measurement_status'] == 'pending'
        and r['result_revision'] == '1' and not r['supersedes_revision'] and not r['revision_reason']
        and not r['gbsa'] and not r['failure_reason'] and not r['QC']
        and (r['R_external_holdout'] == 'True') == (r['candidate_id'] in R) for r in template))
    metadata = read(prepared / 'manifest.json')
    check('versioned_template_metadata_refers_to_active_handoff', metadata['binding_revision'] == bound['revision']
          and metadata['handoff_directory'] == bound['handoff_directory']
          and set(metadata['added_fields']) == {'failure_reason', 'result_revision', 'supersedes_revision', 'revision_reason'})
    confirmation = read(ROOT / 'reports' / TASK / 'measurement_protocol_confirmation.json')
    check('team_protocol_and_units_not_invented', confirmation['protocol_id'] == 'PENDING_PROTOCOL'
          and confirmation['units'] is None and confirmation['D0_protocol_reference'] is None
          and confirmation['target'] == 'standalone gbsa' and confirmation['direction'] == 'minimize')
    check('model_record_templates_are_not_real_frozen_records', all(
          read(ROOT / 'reports' / TASK / (name + '_model_record_template.json'))['status'] == 'TEMPLATE_ONLY'
          and read(ROOT / 'reports' / TASK / (name + '_model_record_template.json'))['model_id'] == ''
          for name in ('old', 'new')))
    guide = (ROOT / 'docs/项目记录/1000条候选测量交接与标签返回接口_20261031.md').read_text(encoding='utf-8')
    check('documented_commands_match_explicit_interfaces', all(command in guide for command in
          ['cli prepare', 'cli receive --input', 'cli export-nonr --output',
           'cli freeze-evaluation --record', 'cli reveal-r --freeze-id', '--pin-protocol']))
    protocol_source = (ROOT / f'scripts/reproduction/{TAG}/protocol_binding.py').read_text(encoding='utf-8')
    check('binding_checks_new_label_return_store', 'label_returns_v1/state.json' in protocol_source
          and "get('received_total', 0)" in protocol_source)
    store = cp / 'label_returns_v1'
    state = read(store / 'state.json')
    check('no_actual_labels_or_R_reveal_or_model_freeze', state['received_total'] == 0 and state['pending_total'] == 1000
          and read(store / 'nonR/current.json') == {} and read(store / 'sealed_R/current.json') == {}
          and not list((store / 'receipts').iterdir()) and not (store / 'evaluation_freeze.json').exists()
          and not (store / 'R_revealed.json').exists())
    prior = read(ROOT / f'evidence/{TAG}/protocol_binding_20261031/independent_review/COMPLETE.json')
    check('existing_478_scientific_audit_reused', prior['status'] == 'PASS_INDEPENDENT_PROTOCOL_AND_DELIVERY_AUDIT'
          and prior['scientific_checks_passed'] == 478 and prior['failed_checks'] == [])
    tests = [read(path) for path in sorted(DEST.glob('cpu_tests_*.json'))]
    latest = tests[-1]
    check('latest_15_CPU_contracts_passed_no_model_import', latest['status'] == 'PASS' and latest['tests'] == 15
          and latest['failures'] == latest['errors'] == 0 and latest['model_modules_loaded'] == [])
    fixture = Path(latest['fixture_root'])
    tree = ast.parse((ROOT / 'tests/test_one_shot_label_returns_20261031.py').read_text(encoding='utf-8'))
    test_names = sorted(n.name for c in tree.body if isinstance(c, ast.ClassDef)
                        for n in c.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_'))
    def case(name):
        return fixture / f'{test_names.index(name):02d}'
    positive = ['test_partial_returns_sealed_and_exported_by_frozen_R',
                'test_failed_row_kept_and_pending_does_not_erase_it',
                'test_result_revision_preserves_previous_failure_and_requires_reason',
                'test_R_only_return_locks_protocol_and_no_truth_in_errors',
                'test_explicit_reveal_in_fixture_after_both_models_frozen']
    for name in positive:
        directory = case(name) / 'runs' / TAG / 'checkpoints' / 'label_returns_v1'
        for group, is_R in (('nonR', False), ('sealed_R', True)):
            history = events(directory / group / 'events.jsonl')
            expected = {}
            valid = True
            for row in history:
                key = row['candidate_id']
                valid &= key in by_id and (key in R) == is_R and row['sequence'] == by_id[key]['sequence']
                valid &= row['protocol_id'] == 'CPU_LABEL_RETURN_PROTOCOL_V1'
                old = expected.get(key)
                if old:
                    valid &= row['result_revision'] == old['result_revision'] + 1 and row['supersedes_revision'] == old['result_revision'] and bool(row['revision_reason'])
                else:
                    valid &= row['result_revision'] == 1 and row['supersedes_revision'] is None
                if row['measurement_status'] == 'pass':
                    valid &= math.isfinite(float(row['gbsa'])) and row['QC'] == 'pass'
                else:
                    valid &= row['measurement_status'] == 'fail' and row['gbsa'] == '' and bool(row['failure_reason']) and row['QC'] == 'fail'
                expected[key] = row
            check(name + '_' + group + '_identity_status_revision_chain', valid and read(directory / group / 'current.json') == expected)
        public = [directory / 'state.json'] + list((directory / 'receipts').glob('*.json'))
        public += [p for p in (directory / 'nonR').iterdir() if p.is_file()]
        check(name + '_no_R_truth_or_failure_text_in_public_records', all(
            '-887.4321' not in p.read_text(encoding='utf-8-sig')
            and 'R_PRIVATE_REASON_887' not in p.read_text(encoding='utf-8-sig') for p in public))
    partial = case('test_partial_returns_sealed_and_exported_by_frozen_R')
    _, exported = rows(partial / 'training_nonR.csv')
    check('nonR_export_has_no_R_and_no_R_truth', len(exported) == 1
          and all(r['candidate_id'] not in R and r['measurement_status'] == 'pass' for r in exported)
          and '-887.4321' not in (partial / 'training_nonR.csv').read_text(encoding='utf-8-sig'))
    revision = case('test_result_revision_preserves_previous_failure_and_requires_reason')
    history = events(revision / 'runs' / TAG / 'checkpoints/label_returns_v1/nonR/events.jsonl')
    check('failed_then_recalculated_candidate_keeps_original_failure', len(history) == 2
          and history[0]['candidate_id'] == history[1]['candidate_id']
          and history[0]['measurement_status'] == 'fail' and history[0]['gbsa'] == ''
          and history[1]['measurement_status'] == 'pass' and history[1]['result_revision'] == 2)
    rejected = case('test_invalid_batch_commits_nothing') / 'runs' / TAG / 'checkpoints/label_returns_v1'
    check('invalid_batch_no_partial_commit', read(rejected / 'state.json')['received_total'] == 0
          and read(rejected / 'nonR/current.json') == read(rejected / 'sealed_R/current.json') == {})
    released_case = case('test_explicit_reveal_in_fixture_after_both_models_frozen')
    released_store = released_case / 'runs' / TAG / 'checkpoints/label_returns_v1'
    released = read(released_store / 'R_revealed.json')
    _, released_rows = rows(released_case / 'controlled_R_release.csv')
    gate_path = released_store / 'evaluation_freezes' / released['freeze_id']
    gate = read(gate_path / 'freeze_record.json')
    _, original_d0 = rows(ROOT / 'data/latest_20261021/dataset.csv')
    old_training = sorted(r['candidate_id'] for r in original_d0)
    valid_training = gate['new_model_record']['training_candidate_ids']
    check('controlled_fixture_reveal_only_after_immutable_pair_gate', set(r['candidate_id'] for r in released_rows) == R
          and len(released_rows) == 100 and all(r['gbsa'] == '-887.4321' for r in released_rows)
          and gate['old_model_record']['training_candidate_ids'] == old_training
          and valid_training == old_training + sorted(set(by_id) - R)
          and gate['R_labels_read'] is False and read(released_store / 'state.json')['received_total'] == 1000)
    for kind in ('old', 'new'):
        _, prediction = rows(gate_path / f'{kind}_R_predictions.csv')
        check(kind + '_frozen_R_prediction_identity', len(prediction) == 100 and {r['candidate_id'] for r in prediction} == R
              and all(r['sequence'] == by_id[r['candidate_id']]['sequence'] and math.isfinite(float(r['pred_gbsa'])) for r in prediction))
    poison = case('test_export_and_freeze_do_not_open_sealed_R_values')
    poison_store = poison / 'runs' / TAG / 'checkpoints/label_returns_v1'
    check('nonR_export_and_freeze_succeed_without_reading_R_store',
          (poison_store / 'sealed_R/current.json').read_text(encoding='utf-8') == 'INTENTIONALLY_UNREADABLE_PRIVATE_R_FILE'
          and (poison_store / 'evaluation_freeze.json').exists())
    changed = case('test_training_revision_invalidates_saved_evaluation_gate')
    changed_store = changed / 'runs' / TAG / 'checkpoints/label_returns_v1'
    old_snapshot = read(changed_store / 'evaluation_freezes/freeze_000001/freeze_record.json')['nonR_training_rows']
    live_record = next(iter(read(changed_store / 'nonR/current.json').values()))
    check('stale_training_gate_not_revealed', live_record['gbsa'] != old_snapshot[0]['gbsa'] and not (changed_store / 'R_revealed.json').exists())
    for name in ('storage.py', 'intake.py', 'evaluation.py', 'cli.py'):
        parsed = ast.parse((ROOT / f'scripts/reproduction/{TASK}/{name}').read_text(encoding='utf-8'))
        imports = [n.module or '' for n in ast.walk(parsed) if isinstance(n, ast.ImportFrom)]
        imports += [v.name for n in ast.walk(parsed) if isinstance(n, ast.Import) for v in n.names]
        check('no_model_import_' + name, not any('torch' in value or 'tabicl' in value or value.endswith('.model') for value in imports))
    all_ok = all(r['pass'] for r in CHECKS)
    result = {'status': 'PASS_INDEPENDENT_HANDOFF_AND_RETURN_AUDIT' if all_ok else 'FAILED',
              'checks': len(CHECKS), 'failed_checks': [r for r in CHECKS if not r['pass']],
              'scientific_checks_reused': 478, 'scientific_checks_rerun': 0,
              'model_calls_added': 0, 'actual_received_labels': 0, 'actual_R_revealed': False,
              'protocol_id': bound['protocol_id'], 'run_marker': 'PARKED',
              'audit_body_wall_seconds': time.time() - started, 'audit_body_CPU_seconds': time.process_time() - cpu,
              'process_start_to_receipt_wall_seconds': time.time() - psutil.Process().create_time(),
              'self_CPU_seconds_through_receipt': time.process_time()}
    for name in ('independent_checks.json', 'independent_audit_result.json'):
        previous = DEST / name
        if previous.exists():
            history = DEST / 'audit_history'
            history.mkdir(exist_ok=True)
            shutil.copy2(previous, history / (previous.stem + '_' + str(time.time_ns()) + '.json'))
    (DEST / 'independent_checks.json').write_text(json.dumps(CHECKS, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (DEST / 'independent_audit_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
