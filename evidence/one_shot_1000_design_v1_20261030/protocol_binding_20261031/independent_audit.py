"""Independent CPU audit of binding metadata and the frozen candidate delivery."""
import ast
import csv
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
TAG = 'one_shot_1000_design_v1_20261030'
DEST = Path(__file__).resolve().parent / 'independent_review'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames), list(reader)


def main():
    started = time.time()
    cpu = time.process_time()
    DEST.mkdir(exist_ok=False)
    scientific = DEST / 'scientific_recheck'
    scientific.mkdir()
    path = ROOT / 'evidence' / TAG / 'independent_delivery_audit_20261031/recompute.py'
    spec = importlib.util.spec_from_file_location('saved_record_independent_recheck', path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.DEST = scientific
    audit.main()
    saved = read(scientific / 'audit_result.json')
    checks = []
    def check(name, ok):
        checks.append({'check': name, 'pass': bool(ok)})
    check('frozen_design_and_saved_prediction_recomputation', not saved['checks_failed'])
    run = ROOT / 'runs' / TAG
    cp = run / 'checkpoints'
    state = read(cp / 'protocol_binding.json')
    fingerprint = read(cp / 'fingerprint.json')
    manifest = read(cp / 'batch_manifest.json')
    packet = cp / state['handoff_directory']
    check('unknown_protocol_remains_pending', state['protocol_id'] == 'PENDING_PROTOCOL'
          and state['approved_protocols'] == [] and state['revision'] == 0
          and state['status'] == 'awaiting_protocol')
    check('both_manifests_and_fingerprints_agree', manifest == read(packet / 'batch_manifest.json')
          and fingerprint == read(packet / 'fingerprint.json') and fingerprint == manifest['fingerprint']
          and manifest['protocol_id'] == state['protocol_id']
          and fingerprint['config']['protocol_id'] == state['protocol_id'])
    required = ['candidates_1000.csv', 'candidates_1000.fasta', 'measurement_order.csv',
                'labels_return_template.csv', 'anchors.csv', 'mechanism_neighborhoods.csv',
                'coverage_families.csv', 'R100_frozen.json', 'selection.json',
                'coverage_selection_trace.csv', 'selection_order.csv', 'call_ledger.json',
                '候选1000条_审阅交付包.zip', 'evaluation_protocol.md']
    paths = fingerprint['frozen_record_paths']
    check('protected_artifact_list_complete', all(f'reports/{TAG}/{name}' in paths for name in required)
          and f'runs/{TAG}/config.json' in paths
          and f'configs/experiments/{TAG}/execution.json' in paths)
    for index, relative in enumerate(paths):
        baseline = cp / 'protocol_frozen_records' / f'{index:02d}_{Path(relative).name}'
        check('unchanged_' + relative, baseline.read_bytes() == (ROOT / relative).read_bytes())
    packet_files = required[:8]
    for name in packet_files:
        source = ROOT / 'reports' / TAG / name
        target = packet / name
        if name.endswith('.csv'):
            fields, original = rows(source)
            final_fields, final = rows(target)
            if 'protocol_id' in fields:
                for r in original:
                    r['protocol_id'] = state['protocol_id']
                check('packet_exact_cells_' + name, fields == final_fields and original == final)
                continue
        check('packet_exact_bytes_' + name, source.read_bytes() == target.read_bytes())
    fields, candidates = rows(packet / 'candidates_1000.csv')
    R = read(ROOT / f'reports/{TAG}/R100_frozen.json')['draw_order']
    expected_identity = [{k: row[k] for k in ('candidate_id', 'sequence', 'code',
                            'exclusive_layer', 'R_external_holdout', 'selection_order')}
                         for row in candidates]
    check('fingerprint_exact_candidate_and_R_identity', fingerprint['candidate_identity'] == expected_identity
          and fingerprint['R100_codes'] == R and len(candidates) == 1000
          and sum(r['R_external_holdout'] == 'True' for r in candidates) == 100
          and all((r['R_external_holdout'] == 'True') == (r['code'] in R) for r in candidates))
    check('live_ledger_matches_active_revision', (cp / 'ledger.csv').read_bytes()
          == (packet / 'candidates_1000.csv').read_bytes())
    events = [json.loads(line) for line in (cp / 'protocol_changes.jsonl').read_text(encoding='utf-8').splitlines()]
    check('one_prepare_event_and_idempotent_repeat', len(events) == 1
          and events[0]['action'] == 'initialize_protocol_binding'
          and events[0]['from_protocol_id'] == events[0]['to_protocol_id'] == 'PENDING_PROTOCOL'
          and events[0]['to_revision'] == 0 and events[0]['model_calls_added'] == 0
          and events[0]['measurement_submissions'] == 0)
    for live, name in ((run / 'PARKED', 'run_PARKED'),
                       (cp / 'PARKED', 'checkpoint_PARKED'), (cp / 'state.json', 'state.json')):
        check('initial_state_preserved_' + name, live.read_bytes()
              == (cp / 'protocol_initial_state' / name).read_bytes())
    checkpoint = read(cp / 'state.json')
    check('run_remains_PARKED_and_no_measurements', checkpoint['status'] == 'awaiting_labels'
          and checkpoint['pending'] == 1000 and checkpoint['protocol_id'] == 'PENDING_PROTOCOL'
          and checkpoint['measurement_submissions'] == checkpoint['new_labels'] == 0
          and read(run / 'PARKED')['return_code'] == 3 and not (run / 'DONE').exists())
    source = (ROOT / f'scripts/reproduction/{TAG}/protocol_binding.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(v.name.split('.')[0] for v in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or '').split('.')[0])
    check('binding_module_has_no_model_runtime_import', imported <=
          {'__future__', 'csv', 'hashlib', 'json', 'shutil', 'collections', 'datetime', 'pathlib'})
    tests = read(DEST.parent / 'cpu_test_result.json')
    check('CPU_contract_tests_pass_without_model_modules', tests['tests_passed'] == 13
          and tests['tests_failed'] == 0 and tests['model_modules_loaded'] == [])
    passed = all(c['pass'] for c in checks)
    result = {'status': 'PASS_INDEPENDENT_PROTOCOL_AND_DELIVERY_AUDIT' if passed else 'FAILED',
              'scientific_checks_passed': saved['checks_total'], 'metadata_checks_total': len(checks),
              'failed_checks': [c for c in checks if not c['pass']],
              'model_calls_added': 0, 'measurement_submissions': 0,
              'protocol_id': state['protocol_id'], 'run_marker': 'PARKED',
              'candidate_count': len(candidates), 'external_holdout_count': 100,
              'original_call_ledger': saved['calls'],
              'protocol_binding_gap_closed': True,
              'full_CPU_cost_qualified': False,
              'wall_seconds': time.time() - started, 'CPU_seconds': time.process_time() - cpu}
    (DEST / 'metadata_checks.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (DEST / 'COMPLETE.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
