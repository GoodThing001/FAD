"""Execute the frozen three-arm comparison and saved-record review."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.spearman_pb_localrank_20261109_r1.protocol import (
    CFG, OUT, TAG, TASKS, ARMS, read, write,
)

PFN = '/home/hzeng/envs/tabpfn35_native_20261028/bin/python'


def child(name, args, plan):
    import psutil
    costs = read(OUT/'process_costs.json') if (OUT/'process_costs.json').exists() else []
    consumed = sum(v['wall_seconds'] for v in costs)
    remaining = min(plan['deadline_unix']-time.time(), plan['model_stage_seconds']-consumed)
    if remaining <= 0:
        raise RuntimeError('execution_budget_exhausted')
    start = time.time()
    write(OUT/'controller_budget.json', dict(completed_process_seconds=consumed,
          active_process_start_unix=start))
    log = OUT/'logs'/f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    peak = cpu = gpu_peak = 0.
    gpu_samples = gpu_query_timeouts = 0
    error = None
    with log.open('xb') as stream:
        proc = subprocess.Popen([PFN, '-X', 'utf8', '-B', *args], cwd=ROOT,
                                stdout=stream, stderr=subprocess.STDOUT)
        write(OUT/'active_process.json', dict(name=name, pid=proc.pid, start_unix=start))
        while proc.poll() is None:
            descendants = []
            try:
                root = psutil.Process(proc.pid)
                descendants = [root, *root.children(recursive=True)]
                peak = max(peak, sum(q.memory_info().rss for q in descendants))
                cpu = max(cpu, sum(q.cpu_times().user+q.cpu_times().system for q in descendants))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if name != 'CPU_preflight':
                try:
                    sampled = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
                except subprocess.TimeoutExpired:
                    sampled = None
                    gpu_query_timeouts += 1
                if sampled is not None and sampled.returncode == 0:
                    pids = {q.pid for q in descendants}
                    used = []
                    for line in sampled.stdout.splitlines():
                        fields = [x.strip() for x in line.split(',')]
                        if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) in pids:
                            used.append(float(fields[1])*2**20)
                    if used:
                        gpu_samples += 1
                        gpu_peak = max(gpu_peak, sum(used))
            if peak > 24*2**30 or gpu_peak > 28*2**30 or time.time()-start > remaining:
                error = ('process_tree_RSS_budget' if peak > 24*2**30 else
                         'GPU_process_memory_budget' if gpu_peak > 28*2**30 else 'process_wall_budget')
                for q in reversed(descendants):
                    try:
                        q.terminate()
                    except psutil.NoSuchProcess:
                        pass
                proc.wait(timeout=30)
                break
            time.sleep(2)
    record = dict(name=name, command=[PFN, *args], started_unix=start,
        wall_seconds=time.time()-start, exit_code=proc.returncode,
        CPU_seconds_sampled=cpu, peak_tree_RSS_bytes_sampled=peak,
        GPU_process_peak_bytes_sampled=gpu_peak if gpu_samples else None,
        GPU_samples=gpu_samples, GPU_query_timeouts=gpu_query_timeouts, sampling_seconds=2,
        includes='process startup imports encoding context prediction output and shutdown')
    costs.append(record)
    write(OUT/'process_costs.json', costs)
    if error or proc.returncode:
        raise RuntimeError(error or f'child_exit_{name}_{proc.returncode}')


def batch(name, specs, plan):
    path = OUT/'schedules'/f'{name}.json'
    write(path, specs)
    child(name, ['-m', f'scripts.reproduction.{TAG}.worker', '--schedule', str(path)], plan)


def admit(plan, pilot):
    observed = {}
    for task in TASKS:
        cells = []
        for spec in [v for v in pilot if v['task'] == task]:
            base = OUT/'units'/'development'/task/str(spec['seed'])
            cells.append(sum(read(base/arm/'cost.json')['wall_seconds'] for arm in ARMS))
        observed[task] = max(cells)
    processes = read(OUT/'process_costs.json')
    consumed = sum(v['wall_seconds'] for v in processes)
    full_pilot = sum(v['wall_seconds'] for v in processes if v['name'] == 'pilot')
    slow = max(max(observed.values()), full_pilot/len(pilot))
    estimated = 1.25*slow*84+1800
    available = min(plan['model_stage_seconds']-consumed, plan['deadline_unix']-time.time())
    result = dict(status='PASS' if estimated <= available else 'NOT_COMPLETE_BUDGET',
        pilot_splits=6, pilot_predictions=18, remaining_splits=84,
        remaining_predictions=252, slow_complete_cell_seconds=slow,
        per_task_slowest_seconds=observed, consumed_process_seconds=consumed,
        safety_multiplier=1.25, audit_delivery_reserve_seconds=1800,
        estimated_remaining_seconds=estimated, available_seconds=available,
        shortfall_seconds=max(0, estimated-available),
        frozen_limits=plan['limits'], conditional_confirmation=False)
    write(OUT/'budget_admission.json', result)
    if result['status'] != 'PASS':
        raise RuntimeError('pilot_budget_admission_failed')


def execute():
    plan = read(CFG/'frozen_plan.json')
    splits = read(CFG/'splits.json')['development']
    if (OUT/'execution_started.json').exists():
        raise RuntimeError('task_already_started_no_automatic_retry')
    write(OUT/'execution_started.json', dict(time_unix=time.time(), pid=os.getpid()))
    child('CPU_preflight', ['-m', f'scripts.reproduction.{TAG}.cpu_tests'], plan)
    child('synthetic', ['-m', f'scripts.reproduction.{TAG}.worker', '--synthetic'], plan)
    ledger = read(OUT/'call_ledger.json')
    assert [ledger[k] for k in ('contexts','predictions','views')] == [3,9,72]
    write(OUT/'preflight_complete.json', dict(status='PASS', contexts=3, predictions=9, views=72))
    pilot = [v for task in TASKS for v in splits[task][:2]]
    rest = [v for task in TASKS for v in splits[task][2:]]
    batch('pilot', pilot, plan)
    admit(plan, pilot)
    batch('development', rest, plan)
    from scripts.reproduction.spearman_pb_localrank_20261109_r1.analysis import analyze, write_report
    decision = analyze()
    assert decision['status'] != 'NOT_COMPLETE'
    write_report('COMPLETE', decision)
    return decision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    started = time.time()
    try:
        decision = execute()
        with args.output.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['task','status','decision'])
            writer.writeheader()
            writer.writerow(dict(task=TAG, status='COMPLETE', decision=decision['status']))
        write(OUT/'execution_complete.json', dict(status='COMPLETE', decision=decision['status'],
            finished_unix=time.time(), driver_wall_seconds=time.time()-started, models_stopped=True))
    except BaseException as error:
        write(OUT/'failure.json', dict(status='NOT_COMPLETE', error=repr(error),
            traceback=traceback.format_exc(), time_unix=time.time()))
        try:
            from scripts.reproduction.spearman_pb_localrank_20261109_r1.analysis import write_report
            write_report('NOT_COMPLETE')
        except BaseException as report_error:
            write(OUT/'report_failure.json', dict(error=repr(report_error)))
        write(OUT/'execution_complete.json', dict(status='NOT_COMPLETE', error=repr(error),
            finished_unix=time.time(), driver_wall_seconds=time.time()-started))
        raise


if __name__ == '__main__':
    main()
