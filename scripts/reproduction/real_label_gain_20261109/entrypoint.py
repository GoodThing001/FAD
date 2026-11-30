"""Run 30 paired validation splits and three frozen external prediction contexts."""
import argparse
import gc
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
from datetime import datetime, timezone
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'scripts.reproduction.real_label_gain_20261109'
from .common import (CFG, OUT, ROOT, TAG, SEED, Ledger, arm_training, code_text,
                     codes, load_groups, read, table, validate_split, write)


def run_arm(runtime, training, query, folder):
    runtime.ledger.tick()
    ids = [r['candidate_id'] for r in training]
    assert not set(ids).intersection(r['candidate_id'] for r in query), 'QUERY_IN_TRAINING'
    assert query == sorted(query, key=code_text), 'QUERY_ORDER'
    folder.mkdir(parents=True, exist_ok=False)
    table(folder / 'training_rows.csv', training)
    table(folder / 'query_identity.csv', [dict(candidate_id=r['candidate_id'], sequence=r['Sequence']) for r in query])
    model = runtime.fit(codes(training), np.asarray([float(r['gbsa']) for r in training]),
                        np.asarray(ids), SEED, folder / 'context')
    prediction = model.predict(codes(query), np.asarray([r['candidate_id'] for r in query]), 'query')
    predictions = [dict(candidate_id=r['candidate_id'], sequence=r['Sequence'], pred_gbsa=float(p))
                   for r, p in zip(query, prediction)]
    table(folder / 'predictions.csv', predictions)
    record = {'training_candidate_ids': ids, 'training_rows': training, 'predictions': predictions,
              'prediction_file': (folder / 'predictions.csv').relative_to(ROOT).as_posix(),
              'context_file': (folder / 'context/context.json').relative_to(ROOT).as_posix()}
    write(folder / 'completed.json', {'training_rows': len(training), 'query_rows': len(query),
                                     'seed': SEED, 'physical_predictions': 1, 'views': 8})
    del model
    gc.collect()
    runtime.t.cuda.empty_cache()
    return record


def execute(output):
    from .model import Runtime
    plan = read(CFG / 'frozen_plan.json')
    assert read(OUT / 'CPU_RULE_TESTS_PASS.json')['success']
    assert not (OUT / 'started.json').exists(), 'NO_AUTOMATIC_RETRY'
    groups = load_groups()
    specs = read(CFG / 'shared_splits.json')
    assert len(specs) == len({s['seed'] for s in specs}) == 30
    for spec in specs:
        validate_split(spec, [r['candidate_id'] for r in groups['N']])
    started, cpu = time.time(), time.process_time()
    write(OUT / 'started.json', {'started_unix': started, 'pid': os.getpid(), 'model_seed': SEED})
    ledger = Ledger()
    def timeout(signum, frame):
        raise TimeoutError('FROZEN_EXECUTION_DEADLINE')
    if sys.platform != 'win32':
        signal.signal(signal.SIGALRM, timeout)
        signal.signal(signal.SIGTERM, timeout)
        signal.alarm(max(1, int(min(plan['model_process_wall_seconds'],
                                   plan['created_unix'] + plan['numeric_cutoff_seconds'] - time.time()))))
    try:
        runtime = Runtime(ledger, 'prediction')
        completed = 0
        for spec in specs:
            folder = OUT / 'internal' / str(spec['seed'])
            folder.mkdir(parents=True, exist_ok=False)
            write(folder / 'split.json', spec)
            selected_ids = set(spec['val_ids'])
            query = sorted([r for r in groups['N'] if r['candidate_id'] in selected_ids], key=code_text)
            table(folder / 'validation_truth.csv', [dict(candidate_id=r['candidate_id'], sequence=r['Sequence'],
                                                         gbsa=r['gbsa']) for r in query])
            for name, training in arm_training(groups, spec['train_ids']).items():
                run_arm(runtime, training, query, folder / name)
                completed += 1
                write(OUT / 'progress.json', {'contexts_complete': completed, 'contexts_max': 93,
                      'phase': 'internal', 'split_seed': spec['seed'], 'arm': name,
                      'ledger': ledger.values, 'time_unix': time.time()})
                print(f'{completed}/93 internal {spec["seed"]} {name}', flush=True)
        query = sorted(groups['R'], key=code_text)
        frozen = {}
        for name, training in arm_training(groups).items():
            frozen[name] = run_arm(runtime, training, query, OUT / 'final' / name)
            completed += 1
            write(OUT / 'progress.json', {'contexts_complete': completed, 'contexts_max': 93,
                  'phase': 'final_R_identity_only', 'arm': name,
                  'ledger': ledger.values, 'time_unix': time.time()})
            print(f'{completed}/93 final {name}', flush=True)
        runtime.close()
        expected = {'model_loads_attempted': 1, 'model_loads_completed': 1,
                    'contexts_attempted': 93, 'contexts_completed': 93,
                    'predicts_attempted': 93, 'predicts_returned': 93, 'predicts_completed': 93,
                    'views_charged': 744, 'views_completed': 744}
        assert ledger.values == expected
        write(OUT / 'final/frozen_three_arms.json', {
            'status': 'FROZEN', 'frozen_at': datetime.now(timezone.utc).isoformat(),
            'arms': frozen, 'scorer_identity': read(CFG / 'scorer.json'), 'seed': SEED,
            'query_contract': {'query_set': 'R100_only', 'ordering': 'ACGU_12_code',
                               'max_batch_rows': 256, 'candidate_ids': [r['candidate_id'] for r in query]},
            'R_labels_read': False, 'all_internal_contexts_complete': True,
            'ledger': ledger.values,
        })
        write(OUT / 'process_costs.json', {'CPU_seconds': time.process_time() - cpu,
              'wall_seconds': time.time() - started, 'ledger': ledger.values,
              'scope': 'GPU worker including context preparation and prediction evidence', 'monetary_cost': None})
        write(OUT / 'prediction_complete.json', {'status': 'PREDICTIONS_FROZEN_AWAITING_LOCAL_AUDIT',
              'contexts': 93, 'R_labels_read': False, 'finished_unix': time.time()})
        table(output, [{'status': 'PREDICTIONS_FROZEN_AWAITING_LOCAL_AUDIT', 'contexts': 93,
                        'predicts': 93, 'views': 744, 'R_labels_read': False}])
        return 0
    except BaseException as exc:
        write(OUT / 'FAILED.json', {'error': repr(exc), 'traceback': traceback.format_exc(),
              'ledger': ledger.values, 'wall_seconds': time.time() - started,
              'CPU_seconds': time.process_time() - cpu, 'automatic_retry': False})
        raise
    finally:
        if sys.platform != 'win32':
            signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-tests', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_tests:
        from .cpu_tests import execute as test
        return test(args.output)
    return execute(args.output)


if __name__ == '__main__':
    raise SystemExit(main())
