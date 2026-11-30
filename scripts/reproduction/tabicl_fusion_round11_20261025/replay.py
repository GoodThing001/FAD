"""Six predeclared fresh official-context prediction replays."""
from __future__ import annotations
import argparse
from pathlib import Path
import resource
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.reproduction.tabicl_fusion_round11_20261025.common import Budget,p12,outer_split,plan,save_csv,save_json
from scripts.reproduction.tabicl_round10_20261025.model import Runtime


def main():
    parser=argparse.ArgumentParser()
    for key in ("data","output","log-dir"):parser.add_argument("--"+key,required=True)
    args=parser.parse_args();out=Path(args.log_dir);out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(ROOT/args.data);x=p12(frame.Sequence);budget=Budget();budget.check()
    cpu=time.process_time();runtime=Runtime();torch=runtime.torch
    save_json(out/"startup_resource.json",{"cpu_seconds":time.process_time()-cpu,**runtime.startup})
    rows=[]
    for seed in plan()["implementation_and_audit"]["independent_gpu_development_replay_seeds"]:
        phase="random" if seed<123000 else "motif"
        original=ROOT/f"runs/tabicl_fusion_round11_20261025_development_{phase}"
        if not (original/"DONE").exists():raise ValueError("completed_development_source_required")
        train,test=outer_split(frame.Sequence.tolist(),seed,phase)
        cpu=time.process_time();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);start.record()
        kwargs=dict(plan()["members"]["T_TABICL"]["public_model"]["model_kwargs"],random_state=seed,
                    model_path=str(ROOT/plan()["members"]["T_TABICL"]["public_model"]["weight_path"]))
        model=runtime.cls(**kwargs)
        with torch.inference_mode():model.fit(x[train],frame.gbsa.iloc[train].to_numpy(float))
        original_forward=model.model_._inference_forward
        count=[0]
        def counted(*values,**options):
            count[0]+=int(values[0].shape[0])
            return original_forward(*values,**options)
        model.model_._inference_forward=counted
        with torch.inference_mode():prediction=np.asarray(model.predict(x[test],output_type="mean"))
        end.record();end.synchronize()
        if count[0]!=8:raise ValueError("eight_replay_views")
        saved=pd.read_csv(original/f"checkpoints/cells/{phase}_{seed}_T_TABICL.csv",float_precision="round_trip")
        tolerance=plan()["implementation_and_audit"]["gpu_replay_tolerance"]
        difference=float(np.max(abs(prediction-saved.prediction.to_numpy())))
        if not np.allclose(prediction,saved.prediction,atol=tolerance["absolute"],rtol=tolerance["relative"]):
            raise ValueError("independent_official_prediction_replay")
        save_csv(out/f"replay_{seed}.csv",pd.DataFrame({"canonical_index":test,
            "candidate_id":frame.candidate_id.iloc[test].to_numpy(),"prediction":prediction}))
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
        ledger={"seed":seed,"cpu_seconds":time.process_time()-cpu,"gpu_elapsed_seconds":start.elapsed_time(end)/1000,
            "context_fits":1,"predict_calls":1,"logical_views":count[0],
            "physical_wall_seconds":time.perf_counter()-started,"peak_rss_gib":peak,
            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30}
        save_json(out/f"audit_resource_{seed}.json",ledger)
        if peak>16 or max(ledger["peak_allocated_gib"],ledger["peak_reserved_gib"])>24:raise RuntimeError("replay_memory_budget")
        del model;torch.cuda.empty_cache();budget.check()
        rows.append({"seed":seed,"phase":phase,"status":"PASS","max_abs_difference":difference,"logical_views":count[0]})
    save_csv(Path(args.output),pd.DataFrame(rows))
    save_json(out/"audit_replay.json",{"status":"PASS","replays":rows,"resource_totals":budget.check()})


if __name__=="__main__":main()
