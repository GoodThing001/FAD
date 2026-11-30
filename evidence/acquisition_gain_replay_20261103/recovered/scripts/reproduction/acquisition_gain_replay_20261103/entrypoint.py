"""Run paired one-shot offline acquisition and fixed-model predictive evaluation."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'scripts.reproduction.acquisition_gain_replay_20261103'
from .common import ROOT, CFG, OUT, data, read, write, table, code_array, Ledger, validate_split
from .acquisition import visible, choose
from .statistics import metrics, summarize


def save_trace(folder, arm, block, result):
    destination = folder/f'block_{block}'/arm
    destination.mkdir(parents=True)
    trace = result['trace']
    np.savez_compressed(destination/'queries.npz', key=np.array([r[0] for r in trace], dtype=np.uint32),
                        prediction=np.array([r[1] for r in trace]), parent=np.array([-1 if r[2] is None else r[2] for r in trace], dtype=np.int32))
    with gzip.open(destination/'events.json.gz', 'wt', encoding='utf-8') as handle:
        json.dump(result['events'], handle, separators=(',', ':'))
    write(destination/'summary.json', {k: result[k] for k in ['arm', 'seed', 'block', 'initial_points', 'cap', 'archive', 'stop_reason']})


def replay(output):
    from .model import Runtime
    plan = read(CFG/'frozen_plan.json')
    assert read(OUT/'CPU_RULE_TESTS_PASS.json')['success']
    assert not (OUT/'started.json').exists(), 'NO_AUTOMATIC_RETRY'
    started, cpu = time.time(), time.process_time()
    write(OUT/'started.json', {'started_unix': started, 'pid': os.getpid()})
    ledger = Ledger()
    records = []
    try:
        runtime = Runtime(ledger, 'replay')
        frame, keys, y, digest = data()
        ids = np.array([r['candidate_id'] for r in frame])
        index = {int(k): i for i, k in enumerate(keys)}
        for ordinal, spec in enumerate(read(CFG/'shared_splits.json'), 1):
            validate_split(spec)
            folder = OUT/spec['phase']/str(spec['seed'])
            folder.mkdir(parents=True, exist_ok=False)
            write(folder/'split.json', spec)
            L, U, H = [np.array(spec[k], dtype=int) for k in ['L', 'U', 'H']]
            initial = runtime.fit(code_array(keys[L]), y[L], ids[L], spec['model_seed'], folder/'initial_context')
            query = spec['query_keys']
            query_ids = np.array(['Q_'+str(k).zfill(8) for k in query])
            raw = initial.predict(code_array(query), query_ids, 'acquisition_queries')
            prediction = dict(zip(query, map(float, raw)))
            choices, selection = choose(visible(frame, keys, spec), prediction, spec['seed'],
                                       lambda a, b, r: save_trace(folder/'search', a, b, r))
            selected = {m: [index[k] for k in chosen] for m, chosen in choices.items()}
            commitment = {'committed_unix': time.time(), 'methods': selected, 'batch_size_each': 900,
                          'candidate_ids': {m: ids[v].tolist() for m, v in selected.items()}, 'selection_labels': 'L only',
                          'U_labels_revealed': False, 'H_labels_revealed': False}
            write(folder/'committed_batches.json', commitment)
            write(folder/'selection.json', selection)
            write(folder/'oracle_reveal.json', {'reveal_unix': time.time(), 'selected_indices': selected,
                  'selected_labels': {m: y[v] for m, v in selected.items()}, 'role': 'historical truth revealed once after all selectors commit'})
            baseline_pred = initial.predict(code_array(keys[H]), ids[H], 'H_evaluation')
            baseline = metrics(y[H], baseline_pred)
            np.savez_compressed(folder/'initial_evaluation.npz', indices=H, candidate_id=ids[H], truth=y[H], prediction=baseline_pred)
            baseline_row = {'phase': spec['phase'], 'seed': spec['seed'], 'method': 'initial', **baseline, 'learning_increment': 0.}
            records.append(baseline_row)
            del initial
            for method in ['v2_R', 'VNS', 'greedy']:
                train = sorted(spec['L']+selected[method], key=lambda i: frame[i]['candidate_id'])
                model = runtime.fit(code_array(keys[train]), y[train], ids[train], spec['model_seed'], folder/method/'context')
                pred = model.predict(code_array(keys[H]), ids[H], 'H_evaluation')
                final = metrics(y[H], pred)
                np.savez_compressed(folder/method/'evaluation.npz', indices=H, candidate_id=ids[H], truth=y[H], prediction=pred,
                                    train_indices=train, selected_indices=selected[method])
                row = {'phase': spec['phase'], 'seed': spec['seed'], 'method': method, **final,
                       'learning_increment': final['spearman']-baseline['spearman']}
                write(folder/method/'record.json', row)
                records.append(row)
                del model
            write(folder/'COMPLETE.json', {'status': 'COMPLETE_PAIRED_CELL', 'selected_labels_each': 900})
            table(OUT/'metrics.csv', records)
            write(OUT/'progress.json', {'cells_complete': ordinal, 'cells_total': 200, 'phase': spec['phase'], 'seed': spec['seed'], 'ledger': ledger.values, 'time_unix': time.time()})
            print(f"{ordinal}/200 {spec['phase']} {spec['seed']} M={len(selection['M'])} S={len(selection['S'])} C={len(selection['C'])}", flush=True)
        runtime.close()
        decision = summarize(records)
        write(OUT/'decision.json', decision)
        from .independent_audit import audit
        write(OUT/'independent_audit.json', audit())
        write(OUT/'process_costs.json', {'wall_seconds': time.time()-started, 'CPU_seconds': time.process_time()-cpu, 'ledger': ledger.values,
                                      'scope': 'single replay process including model, selection and independent audit', 'monetary_cost': None})
        table(output, [{'status': 'COMPLETE_AUDITED_OFFLINE_REPLAY', 'cells': 200, 'new_real_labels': 0, 'measurement_submissions': 0}])
        return 0
    except BaseException as exc:
        write(OUT/'FAILED.json', {'error': repr(exc), 'traceback': traceback.format_exc(), 'ledger': ledger.values,
              'wall_seconds': time.time()-started, 'CPU_seconds': time.process_time()-cpu, 'automatic_retry': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['cpu-tests', 'replay'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'cpu-tests':
        from .cpu_tests import execute
        return execute(args.output)
    return replay(args.output)


if __name__ == '__main__':
    raise SystemExit(main())
