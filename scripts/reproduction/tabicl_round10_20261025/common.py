"""Frozen inputs, evaluation and cumulative execution budgets."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from scripts.reproduction.rnafm_round9_20261025.common import metrics,outer_split,save_csv,save_json

ROOT=Path(__file__).resolve().parents[3]
PLAN_PATH=ROOT/"configs/experiments/tabicl_round10_20261025/frozen_plan.json"
REPORT=ROOT/"reports/tabicl_round10_20261025/execution"
POSITIONS=np.array([115,116,117,118,119,133,134,135,136,137,138,139])
ARMS=("T_TABICL_P12","B_XGB","B_CAT","B_RF","B_FUSION")


def plan():
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def p12(sequences):
    codes=np.array([["ACGU".index(s[p-1]) for p in POSITIONS] for s in sequences],dtype=np.int8)
    return np.eye(4,dtype=np.float32)[codes].reshape(len(codes),48)


def context(frame,train,test):
    x=p12(frame.Sequence)
    return x[train],frame.gbsa.iloc[train].to_numpy(dtype=float),x[test]


class Budget:
    def __init__(self):
        REPORT.mkdir(parents=True,exist_ok=True)
        path=REPORT/"stage_clock.json"
        if not path.exists():
            save_json(path,{"development_started_unix":time.time()})
        self.started=json.loads(path.read_text(encoding="utf-8"))["development_started_unix"]
        self.limits=plan()["budget"]

    def check(self):
        ledgers=[json.loads(path.read_text(encoding="utf-8")) for run in (ROOT/"runs").glob("tabicl_round10_20261025_*")
                 if run.is_dir() for path in (run/"checkpoints").glob("*_resource*.json")]
        cpu=sum(row.get("cpu_seconds",0.0) for row in ledgers)
        gpu=sum(row.get("gpu_elapsed_seconds",0.0) for row in ledgers)
        calls=sum(row.get("predict_calls",0) for row in ledgers)
        views=sum(row.get("logical_view_forwards",0) for row in ledgers)
        if time.time()-self.started>self.limits["development_wall_hours_max"]*3600:
            raise RuntimeError("frozen_development_wall_budget")
        if cpu>self.limits["development_cpu_core_hours_max"]*3600 or gpu>self.limits["development_gpu_elapsed_seconds_max"]:
            raise RuntimeError("frozen_cpu_or_gpu_budget")
        if calls>126 or views>1008:
            raise RuntimeError("frozen_inference_call_budget")
        size=sum(path.stat().st_size for run in (ROOT/"runs").glob("tabicl_round10_20261025_*") if run.is_dir() for path in run.rglob("*") if path.is_file())
        if size>self.limits["new_artifacts_gib_max"]*2**30:
            raise RuntimeError("frozen_artifact_budget")
        return {"cpu_seconds":cpu,"gpu_elapsed_seconds":gpu,"predict_calls":calls,"logical_view_forwards":views,"artifact_bytes":size}
