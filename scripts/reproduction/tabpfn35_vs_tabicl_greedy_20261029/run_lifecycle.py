"""Measure the complete runner and all waited descendants without model calls."""
from pathlib import Path
import os,sys,time,subprocess,json,resource
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.common import CFG,OUT,TAG,read,write
def main():
    plan=read(CFG/'frozen_plan.json');assert not (OUT/'runner_lifecycle.json').exists();start=time.time();argv=[plan['executables']['T'],'-B','scripts/run_experiment.py',str(CFG/'execution.json'),'--run-id',TAG+'_execution'];p=subprocess.Popen(argv,cwd=ROOT);_,status,usage=os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(status)
    write(OUT/'runner_lifecycle.json',{'started_unix':start,'finished_unix':time.time(),'full_runner_wall_seconds':time.time()-start,'full_runner_and_waited_descendants_CPU_seconds':usage.ru_utime+usage.ru_stime,'return_code':p.returncode,'scope':'runner,driver,cold arm controllers,model workers,audit,plots and report; parent aggregation, not additive to child costs','CPU_preflight_separate_receipt':'execution_preparation/cpu_environment_verification/execution_receipt.json','additional_model_calls':0});raise SystemExit(p.returncode)
if __name__=='__main__':main()
