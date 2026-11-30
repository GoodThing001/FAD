"""Bound the standard runner without retries and retain its terminal status."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
TAG = 'real_label_gain_20261109'
OUT = ROOT / 'reports' / TAG


def main():
    os.chdir(ROOT)
    plan = json.loads((ROOT / 'configs/experiments' / TAG / 'frozen_plan.json').read_text())
    remaining = int(min(plan['model_process_wall_seconds'] + 60,
                        plan['created_unix'] + plan['numeric_cutoff_seconds'] - time.time()))
    assert remaining > 0
    command = [sys.executable, '-B', 'scripts/run_experiment.py',
               f'configs/experiments/{TAG}/predict.json', '--run-id', TAG]
    code = subprocess.call(['timeout', '--signal=TERM', '--kill-after=60s', str(remaining) + 's'] + command)
    with (OUT / 'execution_complete.json').open('x') as stream:
        json.dump({'prediction_return_code': code, 'finished_unix': time.time(),
                   'automatic_retry': False}, stream)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
