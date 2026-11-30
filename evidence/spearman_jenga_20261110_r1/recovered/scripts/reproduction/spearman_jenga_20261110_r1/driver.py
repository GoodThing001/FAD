"""Run the frozen sequence experiment with bounded, serial GPU workers."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import psutil

from scripts.reproduction.spearman_jenga_20261110_r1.protocol import (
    ARMS, CFG, OUT, TAG, TASKS, read, write,
)
from scripts.reproduction.spearman_jenga_20261110_r1.analysis import review, review_synthetic


class Controller:
    def __init__(self):
        self.plan = read(CFG/'frozen_plan.json')
        self.splits = read(CFG/'splits.json')
        initial = OUT/'inherited_setup_costs.json'
        self.processes = read(initial) if initial.exists() else []
        self.gpu_seconds = sum(entry['wall_seconds'] for entry in self.processes)
        self.deadline = self.plan['deadline_unix']
        assert read(OUT/'cpu_acceptance.json')['status']=='PASS'
        assert not (OUT/'execution_started.json').exists()
        write(OUT/'execution_started.json',dict(started_unix=time.time(),deadline_unix=self.deadline))

    def worker(self, name, arms, splits, account, caps=None):
        start = time.time()
        end = min(self.deadline,start+self.plan['model_stage_seconds']-self.gpu_seconds)
        assert end>start
        schedule = OUT/'schedule'/f'{name}.json'
        spec = dict(arms=list(arms),splits=splits,account=account,deadline=end)
        if caps is not None:
            spec['caps'] = caps
        write(schedule,spec)
        log = OUT/'logs'/f'{name}.log'
        log.parent.mkdir(exist_ok=True)
        resource = dict(peak_RSS_bytes=0,peak_GPU_MiB=0,CPU_seconds_sampled=0.)
        failure = None
        with log.open('xb') as stream:
            process = subprocess.Popen([sys.executable,'-B','-m',
                    'scripts.reproduction.'+TAG+'.worker',str(schedule)],
                    cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            write(OUT/'controller_budget.json',dict(active_stage=name,pid=process.pid,
                         completed_model_seconds=self.gpu_seconds,active_started_unix=start,
                         active_deadline_unix=end))
            try:
                while process.poll() is None:
                    if time.time()>=end:
                        raise RuntimeError('Wall clock or model stage budget exhausted')
                    try:
                        model = psutil.Process(process.pid)
                        tree = [model,*model.children(recursive=True)]
                        rss = sum(p.memory_info().rss for p in tree)
                        cpu = sum(sum(p.cpu_times()[:2]) for p in tree)
                    except psutil.NoSuchProcess:
                        break
                    gpu = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                                     '--format=csv,noheader,nounits'],text=True,timeout=6)
                    pids = {p.pid for p in tree}
                    used = sum(float(parts[1]) for line in gpu.splitlines()
                               if len(parts:=line.split(','))==2 and parts[0].strip().isdigit()
                               and int(parts[0]) in pids)
                    resource['peak_RSS_bytes'] = max(resource['peak_RSS_bytes'],rss)
                    resource['peak_GPU_MiB'] = max(resource['peak_GPU_MiB'],used)
                    resource['CPU_seconds_sampled'] = max(resource['CPU_seconds_sampled'],cpu)
                    assert rss <= 24*2**30 and used <= 28*1024, 'Resource limit'
                    try:
                        process.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException as error:
                failure = repr(error)
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
            finally:
                code = process.wait()
                elapsed = time.time()-start
                self.gpu_seconds += elapsed
                self.processes.append(dict(stage=name,account=account,arms=list(arms),units=len(splits)*len(arms),
                     wall_seconds=elapsed,exit_code=code,failure=failure,**resource))
                write(OUT/'process_costs.json',self.processes)
                write(OUT/'controller_budget.json',dict(active_stage=None,completed_model_seconds=self.gpu_seconds))
        if code or failure:
            raise RuntimeError(f'{name}: worker exit {code}, {failure}. See {log.name}')

    def admission(self,pilot,pending,repeat,arms,name):
        per_task = {}
        for task in TASKS:
            for arm in arms:
                costs = [read(OUT/'units'/s['phase']/task/str(s['seed'])/arm/'cost.json')['wall_seconds']
                         for s in pilot if s['task']==task]
                per_task[(task,arm)] = max(costs)
        estimate = sum(per_task[(s['task'],a)] for s in pending+repeat for a in arms)
        # Cold processes include fresh imports, data loading and fixed asset verification.
        pilot_units = sum(read(OUT/'units'/s['phase']/s['task']/str(s['seed'])/a/'cost.json')['wall_seconds']
                          for s in pilot for a in arms)
        pilot_process = next(p for p in self.processes if p['stage']=='pilot')['wall_seconds']
        overhead = max(0.,pilot_process-pilot_units)
        remaining_processes = 1+len(repeat)*len(arms)
        estimate = (estimate+remaining_processes*overhead)*self.plan['safety_multiplier']
        remaining = self.plan['model_stage_seconds']-self.gpu_seconds
        remaining_wall = self.deadline-time.time()
        result = dict(stage=name,estimated_remaining_model_seconds=estimate,
                      remaining_model_seconds=remaining,remaining_active_seconds=remaining_wall,
                      reserve_seconds=self.plan['reserve_seconds'],
                      per_task_arm_seconds={f'{t}/{a}':v for (t,a),v in per_task.items()},
                      measured_pilot_process_overhead_seconds=overhead,
                      remaining_processes=remaining_processes,
                      PASS=estimate<=remaining and estimate+self.plan['reserve_seconds']<=remaining_wall)
        write(OUT/('budget_admission.json' if name=='development' else 'confirmation_budget_admission.json'),result)
        assert result['PASS'], f'{name} budget admission did not pass: {result}'

    def execute(self):
        specs = self.splits['development']
        repeats = self.splits['repeat']
        pilot = [s for task in TASKS for s in [v for v in specs if v['task']==task][:2]]
        pending = [s for s in specs if s not in pilot]
        synthetic_caps = dict(pfn_context=1,pfn_predict=5,pfn_view=40,outer_predict=15,
                              kernel_fit=2,kernel_step=40)
        self.worker('synthetic',ARMS,[],'preflight',synthetic_caps)
        preflight = Counter(read(OUT/'calls_preflight.json'))
        assert preflight['outer_predict']==15
        review_synthetic(self.plan)
        write(OUT/'preflight_complete.json',dict(status='PASS',counts=dict(preflight)))
        limits = {key:value-preflight[key] for key,value in self.plan['caps'].items()}
        self.worker('pilot',ARMS,pilot,'development',limits)
        self.admission(pilot,pending,repeats,ARMS,'development')
        self.worker('development',ARMS,pending,'development',limits)
        for spec in repeats:
            for arm in ARMS:
                self.worker(f'cold_{spec["task"]}_{arm}',[arm],[spec],'development',limits)
        counts = Counter(read(OUT/'calls_preflight.json'))
        counts.update(read(OUT/'calls_development.json'))
        for key in ('pfn_context','pfn_predict','pfn_view','kernel_fit','kernel_step','outer_predict'):
            assert counts[key]==self.plan['caps'][key], (key,counts[key])
        write(OUT/'development_calls.json',dict(counts))
        audit_start = time.perf_counter()
        result = review(specs,ARMS,'development',self.plan)
        review(repeats,ARMS,'repeat',self.plan,compare=False)
        cold_records = []
        for spec in repeats:
            for arm in ARMS:
                suffix = Path(spec['task'])/str(spec['seed'])/arm/'predictions.npz'
                with np.load(OUT/'units'/'development'/suffix) as a, np.load(OUT/'units'/'repeat'/suffix) as b:
                    assert np.array_equal(a['test_ids'],b['test_ids'])
                    diff = abs(a['prediction']-b['prediction'])
                    assert np.allclose(a['prediction'],b['prediction'],rtol=1e-5,atol=1e-5), 'Cold repeat mismatch'
                process = next(p for p in self.processes if p['stage']==f'cold_{spec["task"]}_{arm}')
                cold_records.append(dict(task=spec['task'],seed=spec['seed'],arm=arm,
                    max_abs_prediction_difference=float(diff.max()),
                    mean_abs_prediction_difference=float(diff.mean()),
                    cold_end_to_end_seconds=process['wall_seconds']))
        cold = pd.DataFrame(cold_records)
        cold['paired_cost_ratio_to_P_B'] = cold.cold_end_to_end_seconds/cold.task.map(
                cold[cold.arm=='P_B'].set_index('task').cold_end_to_end_seconds)
        cold.to_csv(OUT/'cold_repeat_costs.csv',index=False)
        result['development_review_seconds'] = time.perf_counter()-audit_start
        result['confirmation'] = None
        write(OUT/'decision.json',result)
        result['status'] = ('COMPLETE_ELIGIBLE_FOR_SEPARATE_CONFIRMATION' if result['selected']
                            else 'COMPLETE_NO_ELIGIBLE_CANDIDATE')
        result['confirmation_authorized'] = False
        result.update(model_process_wall_seconds=self.gpu_seconds,
                      active_elapsed_seconds=time.time()-self.plan['started_unix'],
                      model_calls_added_by_audit=0, scientific_units=270, cold_repeat_units=9)
        write(OUT/'decision.json',result)
        write(OUT/'execution_complete.json',result)
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    controller = Controller()
    try:
        assert Path(args.data).resolve()==(ROOT/controller.plan['inputs']['D0']).resolve()
        result = controller.execute()
        with args.output.open('w',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=('status','selected','model_process_wall_seconds'))
            writer.writeheader()
            writer.writerow({k:result[k] for k in writer.fieldnames})
    except BaseException as error:
        write(OUT/'failure.json',dict(status='NOT_COMPLETE',error=repr(error),
                    model_process_wall_seconds=controller.gpu_seconds,traceback=traceback.format_exc()))
        (OUT/'NOT_COMPLETE').touch()
        raise


if __name__=='__main__':
    main()
