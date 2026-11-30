"""CPU-only verification and PARKED completion of saved VNS study records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'scripts.reproduction.rna_vns_ils_20261102'
from .common import ROOT, TAG, read, write, table, require
from .audit_cached import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--ingest')
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if args.resume:
        print(json.dumps({'status': 'PARKED', 'model_calls_added': 0, 'label_intake_enabled': False}))
        return 3
    require(args.ingest is None, 'LABEL_INTAKE_NOT_ENABLED')
    if args.self_test:
        cpu_run = ROOT / 'runs/rna_vns_ils_CPU_5090_20261102/cpu_evidence'
        fixture = Path(read(cpu_run / 'integration_fixture.json')['task'])
        previous = read(cpu_run / 'independent_audit.json')
        receipt = audit(fixture, ROOT, fixture=True)
        for key, value in previous.items():
            if key not in ('CPU_seconds', 'wall_seconds'):
                require(receipt[key] == value, 'REFERENCE_AUDIT_DISAGREEMENT_'+key)
        write(output.parent / 'cached_audit_self_test.json', receipt)
        table(output, [{'status': 'PASS_CACHED_REFERENCE_AUDIT', 'model_calls_added': 0}], ['status', 'model_calls_added'])
        return 0
    import psutil
    task = ROOT / 'reports' / TAG
    started = read(task / 'started.json')
    source_manifest = read(ROOT / 'runs' / TAG / 'run_manifest.json')
    source = ROOT / 'scripts/reproduction/rna_vns_ils_20261102/independent_audit.py'
    require(hashlib.sha256(source.read_bytes()).hexdigest() == source_manifest['source_manifest']['files'][source.relative_to(ROOT).as_posix()], 'REFERENCE_AUDIT_SOURCE_CHANGED')
    ledger_before = (task / 'call_ledger.json').read_bytes()
    preserved = {p.name: p.read_bytes() for p in (task / 'main').iterdir() if p.is_file()}
    cpu_started, wall_started = time.process_time(), time.time()
    receipt = audit(task, ROOT, fixture=False)
    require(time.time()-started['started_unix'] <= 86400, 'ORIGINAL_TASK_DEADLINE')
    require((task / 'call_ledger.json').read_bytes() == ledger_before, 'MODEL_LEDGER_CHANGED')
    require(all((task / 'main' / name).read_bytes() == value for name, value in preserved.items()), 'SAVED_SELECTION_CHANGED')
    write(task / 'independent_audit_cached.json', receipt)
    old_run = ROOT / 'runs' / TAG
    transition = {'original_run': TAG, 'new_completion_run': output.parent.name,
                  'full_saved_record_audit_passed': True, 'inference_search_selection_repeated': False,
                  'model_calls_added': 0, 'reference_audit_source_unchanged': True}
    if not (old_run / 'PARKED').exists():
        process = psutil.Process(started['pid'])
        require(str(ROOT / 'scripts/reproduction/rna_vns_ils_20261102/entrypoint.py') in process.cmdline(), 'UNEXPECTED_CONTROLLER_PROCESS')
        require(not process.children(recursive=True), 'MODEL_OR_OTHER_CHILD_STILL_ACTIVE')
        transition['original_controller_CPU_seconds_before_stop'] = sum(process.cpu_times()[:2])
        transition['action'] = 'stop_redundant_CPU_reference_audit_after_equivalent_audit_pass'
        os.kill(process.pid, signal.SIGINT)
        process.wait(timeout=15)
        deadline = time.time()+15
        while not (old_run / 'FAILED').exists() and time.time() < deadline:
            time.sleep(.1)
        require((old_run / 'FAILED').exists(), 'ORIGINAL_STOP_RECORD_MISSING')
    else:
        transition['action'] = 'original_controller_completed_without_interruption'
    write(task / 'CPU_audit_completion_transition.json', transition)
    checkpoints = output.parent / 'checkpoints'
    checkpoints.mkdir(exist_ok=False)
    state = {'status': 'awaiting_labels', 'batch_id': TAG, 'protocol_id': 'PENDING_PROTOCOL',
             'pending': 1000, 'new_real_labels': 0, 'measurement_submissions': 0, 'R_revealed': False,
             'handoff_directory': str(task / 'main'), 'authoritative_delivery_run': output.parent.name,
             'source_inference_run': TAG, 'model_calls_added_by_completion': 0}
    write(checkpoints / 'state.json', state)
    write(checkpoints / 'PARKED', state)
    write(task / 'READY_FOR_REVIEW.json', state)
    write(task / 'cpu_finalization_costs.json', {'CPU_seconds': time.process_time()-cpu_started,
          'wall_seconds': time.time()-wall_started, 'calendar_seconds_since_original_start': time.time()-started['started_unix'],
          'original_controller': transition, 'model_worker': read(task / 'model_complete.json'),
          'whole_task_CPU_seconds': None, 'monetary_cost': None,
          'scope': 'original controller CPU includes its partial reference audit; model worker body is separate; cached audit is nested in this finalizer'})
    table(output, [{'status': 'READY_FOR_REVIEW_PARKED', 'candidates': 1000, 'model_calls_added': 0}], ['status', 'candidates', 'model_calls_added'])
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
