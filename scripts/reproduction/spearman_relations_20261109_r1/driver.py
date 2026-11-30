"""Execute the fixed development matrix and its single conditional confirmation."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.reproduction.spearman_relations_20261109_r1.protocol import CFG, OUT, EVIDENCE, TAG, TASKS, CANDIDATES, read, write

ICL='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
PFN='/home/hzeng/envs/tabpfn35_native_20261028/bin/python'


def child(name, args, executable, plan):
    import psutil
    costs=read(OUT/'process_costs.json') if (OUT/'process_costs.json').exists() else []
    consumed=sum(item['wall_seconds'] for item in costs)
    remaining=min(plan['deadline_unix']-time.time(),86400-consumed)
    if remaining<=0:
        raise RuntimeError('execution_budget_exhausted')
    start=time.time()
    write(OUT/'controller_budget.json',dict(completed_process_seconds=consumed,active_process_start_unix=start))
    log=OUT/'logs'/f'{name}.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    peak=cpu=0.
    error=None
    with log.open('xb') as f:
        p=subprocess.Popen([executable,'-X','utf8','-B',*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        write(OUT/'active_process.json',dict(name=name,pid=p.pid,start_unix=start))
        while p.poll() is None:
            try:
                proc=psutil.Process(p.pid)
                descendants=[proc,*proc.children(recursive=True)]
                peak=max(peak,sum(q.memory_info().rss for q in descendants))
                cpu=max(cpu,sum(q.cpu_times().user+q.cpu_times().system for q in descendants))
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
            if peak>24*2**30 or time.time()-start>remaining:
                error='process_tree_RSS_budget' if peak>24*2**30 else 'process_wall_budget'
                for q in reversed(descendants):
                    try:q.terminate()
                    except psutil.NoSuchProcess:pass
                p.wait(timeout=30)
                break
            time.sleep(2)
    record=dict(name=name,command=[executable,*args],started_unix=start,wall_seconds=time.time()-start,
                exit_code=p.returncode,CPU_seconds_sampled=cpu,peak_tree_RSS_bytes_sampled=peak,
                sampling_seconds=2,includes='process startup imports model stages computation output and shutdown')
    costs.append(record)
    write(OUT/'process_costs.json',costs)
    if error or p.returncode:
        raise RuntimeError(error or f'child_exit_{name}_{p.returncode}')


def batch(name,specs,plan):
    path=OUT/'schedules'/f'{name}.json'
    write(path,specs)
    for family,exe in [('ICL',ICL),('PFN',PFN)]:
        child(name+'_'+family,['-m',f'scripts.reproduction.{TAG}.worker','--family',family,'--schedule',str(path)],exe,plan)


def budget_admission(plan, pilot):
    per_task={}
    for task in TASKS:
        observed=[]
        for spec in [v for v in pilot if v['task']==task]:
            root=OUT/'units'/'development'/task/str(spec['seed'])
            costs=[read(root/arm/'complete.json')['logical_cost']['wall_seconds']
                   for arm in ['T_B',*CANDIDATES]]
            # RES standalone includes the shared P_B, so it appears only once here.
            observed.append(sum(costs))
        per_task[task]=max(observed)
    processes=read(OUT/'process_costs.json')
    consumed=sum(v['wall_seconds'] for v in processes)
    measured_pilot=sum(v['wall_seconds'] for v in processes if v['name'].startswith('pilot_'))
    slow=max(max(per_task.values()),measured_pilot/len(pilot))
    # The full four-candidate cell bounds the cost of any selected single-candidate confirmation.
    estimated_remaining=1.25*slow*(84+300)+1800
    model_remaining=86400-consumed
    wall_remaining=plan['deadline_unix']-time.time()
    accepted=estimated_remaining<=min(model_remaining,wall_remaining)
    result=dict(status='PASS' if accepted else 'NOT_COMPLETE_BUDGET',
                pilot_complete_splits=len(pilot),slow_full_cell_seconds=slow,
                per_task_slowest_cell_seconds=per_task,consumed_process_seconds=consumed,
                remaining_development_splits=84,conditional_confirmation_splits=300,
                safety_multiplier=1.25,delivery_reserve_seconds=1800,
                estimated_remaining_seconds=estimated_remaining,
                remaining_model_seconds=model_remaining,remaining_active_seconds=wall_remaining,
                shortfall_seconds=max(0,estimated_remaining-min(model_remaining,wall_remaining)))
    write(OUT/'budget_admission.json',result)
    if not accepted:raise RuntimeError('pilot_budget_admission_failed')


def execute():
    from scripts.reproduction.spearman_relations_20261109_r1.worker import Ledger
    plan=read(CFG/'frozen_plan.json')
    splits=read(CFG/'splits.json')
    if (OUT/'execution_complete.json').exists() or (OUT/'execution_started.json').exists():
        raise RuntimeError('task_already_started_no_automatic_retry')
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'execution_started.json',dict(time_unix=time.time(),pid=os.getpid()))
    ledger=Ledger(plan)
    ledger.charge(cpu_fits=12)
    write(OUT/'cpu_acceptance_accounting.json',dict(local_completed_cpu_fits=8,
          remote_cpu_fits_attempted=4,local_test_body_seconds=.639,
          local_tool_wall_seconds=3.7828,local_test_passes=2))
    child('CPU_preflight',['-m',f'scripts.reproduction.{TAG}.cpu_tests'],PFN,plan)
    for family,exe in [('ICL',ICL),('PFN',PFN)]:
        child('synthetic_'+family,['-m',f'scripts.reproduction.{TAG}.worker','--family',family,'--synthetic'],exe,plan)
    write(OUT/'preflight_complete.json',dict(status='PASS',contexts=2,predictions=2,views=16))
    dev=[dict(v,candidates=list(CANDIDATES)) for task in TASKS for v in splits['development'][task]]
    pilot=[dict(v,candidates=list(CANDIDATES)) for task in TASKS for v in splits['development'][task][:2]]
    rest=[v for v in dev if (v['task'],v['seed']) not in {(s['task'],s['seed']) for s in pilot}]
    batch('pilot',pilot,plan)
    budget_admission(plan,pilot)
    batch('development',rest,plan)
    from scripts.reproduction.spearman_relations_20261109_r1.analysis import analyze_phase,write_report
    decision=analyze_phase('development')
    selected=decision.get('selected') or decision.get('selected_candidate')
    if selected is not None:
        assert selected in CANDIDATES
        write(OUT/'selected_candidate.json',dict(candidate=selected,time_unix=time.time(),development=decision))
        confirmation=[dict(v,candidates=[selected]) for task in TASKS for v in splits['confirmation'][task]]
        batch('confirmation',confirmation,plan)
        analyze_phase('confirmation')
    write_report('COMPLETE',selected=selected)
    return selected


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    started=time.time()
    try:
        selected=execute()
        status='COMPLETE'
        with args.output.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['task','status','selected'])
            writer.writeheader();writer.writerow(dict(task=TAG,status=status,selected=selected))
        write(OUT/'execution_complete.json',dict(status=status,selected=selected,finished_unix=time.time(),
              driver_wall_seconds=time.time()-started,models_stopped=True))
    except BaseException as error:
        write(OUT/'failure.json',dict(status='NOT_COMPLETE',error=repr(error),traceback=traceback.format_exc(),time_unix=time.time()))
        try:
            from scripts.reproduction.spearman_relations_20261109_r1.analysis import write_report
            write_report('NOT_COMPLETE')
        except BaseException as report_error:
            write(OUT/'report_failure.json',dict(error=repr(report_error)))
        write(OUT/'execution_complete.json',dict(status='NOT_COMPLETE',error=repr(error),finished_unix=time.time()))
        raise


if __name__=='__main__':main()
