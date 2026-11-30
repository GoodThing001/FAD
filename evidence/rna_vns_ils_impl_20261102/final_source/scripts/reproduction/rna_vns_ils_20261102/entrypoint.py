"""Standard-runner entry for CPU validation and explicitly launched generation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'scripts.reproduction.rna_vns_ils_20261102'
from .common import ROOT, CFG, TAG, dataset, original_R, key, decode, read, write, table, require


def generate(output, identity_root):
    import numpy as np
    from .domain import build, save
    from .pipeline import run_matrix
    from .preflight import inspect
    environment = inspect(identity_root.resolve())
    require(environment['status'] == 'READY_FOR_EXPLICIT_GPU_RUN', 'ENVIRONMENT_OR_ASSETS_NOT_READY_RUN_CPU_PREFLIGHT')
    task = ROOT / 'reports' / TAG
    task.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cpu_started = time.process_time()
    with (task / 'started.json').open('x', encoding='utf-8') as handle:
        json.dump({'started_unix': started, 'pid': os.getpid(), 'model_retry_allowed': False}, handle)
    try:
        frame, reference, digest = dataset()
        domain = build(frame, original_R())
        require(len(domain['X']) == 153137 and len(domain['P']) == 151133, 'FROZEN_POOL_GEOMETRY')
        save(domain, task)
        table(task / 'D0_training.csv', [{'candidate_id': r['candidate_id'], 'code': decode(key(r['Sequence'])), 'gbsa': r['gbsa']} for r in frame], ['candidate_id', 'code', 'gbsa'])
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--stage', 'model-worker',
                   '--output', str(output), '--identity-root', str(identity_root)]
        with (task / 'model_worker.log').open('x', encoding='utf-8') as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=6*3600)
        require(completed.returncode == 0, 'MODEL_WORKER_STOPPED_NO_RETRY')
        saved = np.load(task / 'predictions.npz')
        prediction = {int(k): float(v) for k, v in zip(saved['keys'], saved['prediction'])}
        require(set(prediction) == domain['X'], 'PREDICTION_SET_MISMATCH')
        output_rows = run_matrix(task, domain, reference, prediction, started)
        require(time.time()-started <= 86400, 'TASK_CALENDAR_LIMIT')
        from .independent_audit import audit_packet
        receipt = audit_packet(task, ROOT, fixture=False)
        require(time.time()-started <= 86400, 'TASK_CALENDAR_LIMIT')
        write(task / 'independent_audit.json', receipt)
        checkpoints = output.parent / 'checkpoints'
        checkpoints.mkdir(exist_ok=False)
        state = {'status': 'awaiting_labels', 'batch_id': TAG, 'protocol_id': 'PENDING_PROTOCOL',
                 'pending': 1000, 'new_real_labels': 0, 'measurement_submissions': 0, 'R_revealed': False,
                 'handoff_directory': str(task / 'main')}
        write(checkpoints / 'state.json', state)
        write(checkpoints / 'PARKED', state)
        table(output, [{'status': 'READY_FOR_REVIEW_PARKED', 'candidate_count': len(output_rows), 'R_count': 100}], ['status', 'candidate_count', 'R_count'])
        write(task / 'READY_FOR_REVIEW.json', state)
        write(task / 'costs.json', {'calendar_wall_seconds': time.time()-started,
              'controller_self_CPU_seconds': time.process_time()-cpu_started,
              'model_worker': read(task / 'model_complete.json'),
              'whole_task_CPU_seconds': None, 'monetary_cost': None,
              'scope': 'controller CPU excludes model worker; full startup CPU not independently metered; block and audit costs are nested'})
        return 3
    except BaseException as error:
        write(task / 'FAILED.json', {'status': 'STOPPED_NO_AUTOMATIC_RETRY', 'error': repr(error),
              'traceback': traceback.format_exc(), 'wall_seconds': time.time()-started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['cpu-tests', 'generate', 'model-worker'], required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--identity-root', type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if args.stage == 'cpu-tests':
        import importlib.util
        path = ROOT / 'tests/test_rna_vns_ils_20261102.py'
        spec = importlib.util.spec_from_file_location('rna_vns_CPU_tests', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        receipt = module.execute(output.parent / 'cpu_evidence')
        table(output, [receipt], list(receipt))
        return 0 if receipt['success'] else 1
    if args.stage == 'model-worker':
        from .model_runtime import execute
        task = ROOT / 'reports' / TAG
        require((task / 'started.json').exists(), 'MODEL_REQUIRES_NEW_GENERATION_TASK')
        execute(task, CFG, args.identity_root)
        return 0
    return generate(output, args.identity_root)


if __name__ == '__main__':
    raise SystemExit(main())
