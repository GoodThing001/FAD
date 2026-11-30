"""Create the four fixed, sequence-local RNA-FM representation matrices."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
import torch

from scripts.reproduction.rnafm_round9_20261025.common import save_json,save_csv
from scripts.reproduction.rnafm_round9_20261025.encoder import Encoder,load_official


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",required=True)
    parser.add_argument("--data",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--log-dir",required=True)
    args=parser.parse_args()
    plan=json.loads((ROOT/args.plan).read_text(encoding="utf-8"))
    frame=pd.read_csv(ROOT/args.data,usecols=["candidate_id","Sequence"])
    if len(frame)!=2004 or not frame.Sequence.is_unique or not frame.Sequence.str.len().eq(149).all():
        raise ValueError("active_sequence_contract")
    output=ROOT/args.log_dir
    cache=output/"cache"
    cache.mkdir(parents=True,exist_ok=True)
    model,alphabet,fm,load_seconds=load_official(plan)
    architecture=model.args
    rows=[]
    for kind in ("pretrained","random"):
        if kind=="random":
            started=time.perf_counter()
            torch.manual_seed(plan["encoder"]["random_control"]["seed"])
            model=fm.BioBertModel(architecture,alphabet)
            load_seconds=time.perf_counter()-started
        engine=Encoder(model,alphabet)
        del model
        torch.cuda.reset_peak_memory_stats()
        arrays={view:np.lib.format.open_memmap(cache/f"{kind}_{view}.npy",mode="w+",dtype=np.float32,
                                             shape=(len(frame),dimension)) for view,dimension in (("ORDERED",7680),("FRAGMENT_POOL",1280))}
        started=time.perf_counter()
        encoding_seconds=0.0
        write_seconds=0.0
        for start in range(0,len(frame),128):
            stop=min(start+128,len(frame))
            clock=time.perf_counter()
            a,b=engine.encode(frame.Sequence.iloc[start:stop].tolist())
            encoding_seconds+=time.perf_counter()-clock
            clock=time.perf_counter()
            arrays["ORDERED"][start:stop]=a
            arrays["FRAGMENT_POOL"][start:stop]=b
            for array in arrays.values():
                array.flush()
            write_seconds+=time.perf_counter()-clock
            save_json(output/"extraction_progress.json",{"encoder":kind,"rows":stop,"expected_rows":len(frame)})
            if time.perf_counter()-started>3600:
                raise RuntimeError("frozen_extraction_time_budget")
        peak=torch.cuda.max_memory_allocated()/2**30
        if peak>plan["budget"]["peak_vram_gib_max"]:
            raise RuntimeError("frozen_vram_budget")
        row={"encoder":kind,"n_sequences":len(frame),"load_seconds":load_seconds,
             "encoding_wall_seconds":encoding_seconds,"gpu_seconds":engine.gpu_seconds,
             "write_seconds":write_seconds,"total_seconds":time.perf_counter()-started,
             "peak_allocated_gib":peak,"forward_batches":engine.forward_batches,
             "cache_bytes":sum((cache/f"{kind}_{view}.npy").stat().st_size for view in arrays)}
        rows.append(row)
        save_csv(ROOT/args.output,pd.DataFrame(rows))
        engine.close()
        print(json.dumps(row),flush=True)
    if sum(row["cache_bytes"] for row in rows)>plan["budget"]["representation_cache_gib_max"]*2**30:
        raise RuntimeError("frozen_cache_budget")
    save_json(output/"cache_manifest.json",{"status":"COMPLETE","candidate_ids":frame.candidate_id.tolist(),
        "sequences":frame.Sequence.tolist(),"label_values_used":False,"layer":12,"dtype":"float32",
        "source_commit":plan["encoder"]["source_commit"],"weight_sha256":plan["encoder"]["public_weight_sha256"],
        "random_seed":plan["encoder"]["random_control"]["seed"],"encoder_cost":rows,
        "source_version":fm.__version__,"torch_version":torch.__version__,
        "packages":{name:importlib.metadata.version(name) for name in ("numpy","scipy","scikit-learn","torch")}})


if __name__=="__main__":
    main()
