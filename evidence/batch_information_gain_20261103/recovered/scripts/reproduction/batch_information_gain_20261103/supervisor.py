"""Finite standard-runner execution with a reserved audit/delivery window."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
TAG='batch_information_gain_20261103'
OUT=ROOT/'reports'/TAG


def main():
    os.chdir(ROOT)
    plan=json.loads((ROOT/'configs/experiments'/TAG/'frozen_plan.json').read_text())
    remaining=int(min(plan['model_process_wall_seconds']+60,plan['created_unix']+plan['numeric_cutoff_seconds']-time.time()))
    assert remaining>0
    command=[sys.executable,'-B','scripts/run_experiment.py',f'configs/experiments/{TAG}/replay.json','--run-id',TAG]
    code=subprocess.call(['timeout','--signal=TERM','--kill-after=60s',str(remaining)+'s']+command)
    final_code=None
    if code==0:
        decision=json.loads((OUT/'decision.json').read_text())
        if decision['promote']:
            final_code=subprocess.call([sys.executable,'-B','scripts/run_experiment.py',f'configs/experiments/{TAG}/finalize.json','--run-id',TAG+'_candidates'])
            assert final_code==3
    with (OUT/'execution_complete.json').open('x') as h:
        json.dump({'replay_return_code':code,'candidate_finalization_return_code':final_code,'finished_unix':time.time(),'automatic_retry':False},h)
    return code


if __name__=='__main__':raise SystemExit(main())
