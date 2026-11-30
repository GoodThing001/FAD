"""Measure uncached candidate-to-prediction latency with frozen outer-fold heads."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
import pandas as pd

from scripts.reproduction.rnafm_round9_20261025.common import ARMS,save_json,save_csv
from scripts.reproduction.rnafm_round9_20261025.encoder import Encoder,end_to_end,load_official


def main():
    parser=argparse.ArgumentParser()
    for key in ("plan","data","benchmark-run","output","log-dir"):
        parser.add_argument("--"+key,required=True)
    parser.add_argument("--promoted")
    args=parser.parse_args()
    plan=json.loads((ROOT/args.plan).read_text(encoding="utf-8"))
    run=ROOT/"runs"/args.benchmark_run
    if not (run/"DONE").exists():
        raise ValueError("timing_requires_complete_benchmark")
    config=json.loads((run/"config.json").read_text(encoding="utf-8"))["arguments"]
    if config["phase"]!="random":
        raise ValueError("401_candidate_timing_requires_random_splits")
    frame=pd.read_csv(ROOT/args.data,usecols=["candidate_id","Sequence"])
    cold_started=time.perf_counter()
    model,alphabet,_,checkpoint_load_seconds=load_official(plan)
    engine=Encoder(model,alphabet)
    load_seconds=time.perf_counter()-cold_started
    warmup_started=time.perf_counter()
    engine.encode(frame.Sequence.iloc[:4].tolist())
    warmup_seconds=time.perf_counter()-warmup_started
    arms=(args.promoted,) if args.promoted else ("P12_PT_ORDERED","P12_PT_POOL")
    output=ROOT/args.log_dir
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    stage_clock=json.loads((ROOT/"reports/rnafm_round9_20261025/stage_clock.json").read_text(encoding="utf-8"))
    stage="confirmation" if args.promoted else "development"
    for seed in range(config["seed-start"],config["seed-start"]+config["seeds"]):
        if time.time()-stage_clock[stage]>8*3600:
            raise RuntimeError("frozen_stage_wall_budget")
        bundle_started=time.perf_counter()
        bundle=joblib.load(run/"checkpoints/models"/f"seed_{seed}.joblib")
        bundle_load_seconds=time.perf_counter()-bundle_started
        test=bundle["test"]
        if len(test)!=401:
            raise ValueError("timing_batch_not_401")
        sequences=frame.Sequence.iloc[test].tolist()
        for arm in arms:
            target=output/f"{seed}_{arm}.json"
            if target.exists():
                rows.append(json.loads(target.read_text(encoding="utf-8")))
                continue
            _,single=end_to_end(engine,sequences[:1],ARMS[arm],bundle["transforms"],bundle["heads"][arm])
            _,batch=end_to_end(engine,sequences,ARMS[arm],bundle["transforms"],bundle["heads"][arm])
            if batch["forward_batches"]!=101 or batch["cache_used"]:
                raise ValueError("uncached_inference_contract")
            row={"seed":seed,"recipe_id":arm,"n_candidates":401,"single_seconds":single["seconds"],
                 "warm_401_seconds":batch["seconds"],"forward_batches":batch["forward_batches"],
                 "cold_encoder_load_seconds":load_seconds,"representation_cache_used":False,
                 "checkpoint_cpu_read_seconds":checkpoint_load_seconds,"warmup_seconds":warmup_seconds,
                 "head_bundle_load_seconds":bundle_load_seconds,
                 "cold_model_total_seconds":load_seconds+bundle_load_seconds,
                 "label_values_used":False,"status":"PASS"}
            save_json(target,row)
            rows.append(row)
        save_csv(ROOT/args.output,pd.DataFrame(rows))
        print(json.dumps({"seed":seed,"timing_rows":len(rows)}),flush=True)
    engine.close()


if __name__=="__main__":
    main()
