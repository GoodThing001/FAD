"""Run the frozen implementation contracts without fitting the GBSA table."""
from pathlib import Path
import runpy
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.reproduction.rnafm_round9_20261025.common import save_json


def main():
    tests=runpy.run_path(str(ROOT/"tests/test_rnafm_round9_20261025.py"))
    results=[]
    for name,function in tests.items():
        if name.startswith("test_"):
            start=time.perf_counter()
            function()
            results.append({"name":name,"status":"PASS","seconds":time.perf_counter()-start})
    save_json(ROOT/"reports/rnafm_round9_20261025/implementation_checks.json",{
        "status":"PASS","tests":results,"active_dataset_head_training":False,
        "frozen_parameters_changed":False})
    print("implementation checks:",len(results),"PASS")


if __name__=="__main__":
    main()
