"""Fixed-checkpoint development with six single-threaded control workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import sys
from threading import Event
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import joblib
from joblib import Parallel,delayed
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

from scripts.reproduction.tabicl_round10_20261025.common import ARMS,Budget,metrics,outer_split,p12,plan,save_csv,save_json


def inputs(frame,seed,phase):
    train,test=outer_split(frame.Sequence.tolist(),seed,phase)
    codes=np.array([[s[i-1] for i in plan()["dataset"]["positions_1_based"]] for s in frame.Sequence])
    numeric=np.array([["ACGU".index(base) for base in row] for row in codes])
    distance=np.rint(cdist(numeric[test],numeric[train],"hamming").min(1)*12).astype(int)
    return train,test,distance


def persist(output,frame,seed,phase,arm,train,test,distance,prediction,extra):
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite_prediction")
    name=f"{phase}_{seed}_{arm}"
    y=frame.gbsa.iloc[test].to_numpy(float)
    save_csv(output/"cells"/(name+".csv"),pd.DataFrame({"canonical_index":test,
        "candidate_id":frame.candidate_id.iloc[test].to_numpy(),"truth":y,
        "prediction":prediction,"min_train_hamming":distance}))
    row={"status":"PASS","seed":seed,"phase":phase,"recipe_id":arm,"n_train":len(train),"n_test":len(test),
         "score_unit":"normalized_rank" if arm=="B_FUSION" else "gbsa",
         "prediction_file":name+".csv",**extra,**metrics(y,prediction,test,arm!="B_FUSION")}
    save_json(output/"cells"/(name+".json"),row)
    return row


def controls(seed,phase,frame,output):
    started=time.perf_counter();cpu=time.process_time()
    budget=Budget();budget.check()
    try:
        from scripts.reproduction.refresh_benchmark_20261021 import make_model
        from scripts.reproduction.refresh_features_20261021 import sequence_blocks
        train,test,distance=inputs(frame,seed,phase)
        save_json(output/f"split_{seed}.json",{"seed":seed,"phase":phase,"train":train.tolist(),"test":test.tolist()})
        clock=time.perf_counter();compact=p12(frame.Sequence);p12_seconds=time.perf_counter()-clock
        clock=time.perf_counter();blocks,_=sequence_blocks(frame.Sequence);sequence_seconds=time.perf_counter()-clock
        matrices={"B_XGB":(compact,"XGB"),"B_CAT":(np.concatenate([blocks[b] for b in "PE"],1),"CatBoost"),
                  "B_RF":(np.concatenate([blocks[b] for b in "PKE"],1),"RF")}
        y=frame.gbsa.to_numpy(float);predictions={};states={};rows=[]
        for arm,(matrix,family) in matrices.items():
            clock=time.perf_counter();active=np.flatnonzero(np.ptp(matrix[train],axis=0)>1e-10)
            scaler=StandardScaler().fit(matrix[train][:,active])
            a,b=scaler.transform(matrix[train][:,active]),scaler.transform(matrix[test][:,active])
            preprocessing=time.perf_counter()-clock
            model=make_model(family,seed)
            clock=time.perf_counter();model.fit(a,y[train]);fitting=time.perf_counter()-clock
            clock=time.perf_counter();predictions[arm]=np.asarray(model.predict(b),dtype=float);prediction_seconds=time.perf_counter()-clock
            states[arm]={"active":active,"scaler":scaler,"model":model,"family":family}
            feature_seconds=p12_seconds if arm=="B_XGB" else sequence_seconds
            rows.append(persist(output,frame,seed,phase,arm,train,test,distance,predictions[arm],
                {"feature_seconds":feature_seconds,"preprocessing_seconds":preprocessing,"fit_seconds":fitting,
                 "prediction_seconds":prediction_seconds,"total_seconds":feature_seconds+preprocessing+fitting+prediction_seconds}))
        clock=time.perf_counter()
        fusion=sum(rankdata(predictions[arm])/len(test) for arm in matrices)/3
        rank_seconds=time.perf_counter()-clock
        total=p12_seconds+sequence_seconds+sum(row["total_seconds"]-row["feature_seconds"] for row in rows)+rank_seconds
        rows.append(persist(output,frame,seed,phase,"B_FUSION",train,test,distance,fusion,
            {"feature_seconds":p12_seconds+sequence_seconds,"rank_seconds":rank_seconds,"total_seconds":total}))
        clock=time.perf_counter()
        path=output/"models"/f"controls_{seed}.joblib";path.parent.mkdir(exist_ok=True)
        joblib.dump({"seed":seed,"train":train,"test":test,"members":states},path,compress=3)
        io_seconds=time.perf_counter()-clock
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
        save_json(output/f"control_resource_{seed}.json",{"seed":seed,"cpu_seconds":time.process_time()-cpu,
            "physical_wall_seconds":time.perf_counter()-started,"fixed_member_fits":3,
            "artifact_write_seconds":io_seconds,"peak_rss_gib":peak,"predict_calls":0,"logical_view_forwards":0})
        if peak>16:raise RuntimeError("frozen_process_rss_budget")
        budget.check()
        return rows
    except Exception as error:
        save_json(output/f"control_{seed}_FAILED.json",{"seed":seed,"reason":repr(error)})
        raise


def run_controls(seeds,phase,frame,output,workers,stop):
    rows=[]
    with Parallel(n_jobs=workers,backend="loky",inner_max_num_threads=1) as parallel:
        for start in range(0,len(seeds),workers):
            if stop.is_set():raise RuntimeError("development_stopped_after_failed_cell")
            batch=parallel(delayed(controls)(seed,phase,frame,output) for seed in seeds[start:start+workers])
            rows.extend(row for current in batch for row in current)
            save_csv(output/"controls_metrics.csv",pd.DataFrame(rows))
    return rows


def candidate(seed,phase,frame,output,runtime):
    from scripts.reproduction.tabicl_round10_20261025.model import Recorder,fitted_state
    budget=Budget();budget.check()
    cpu=time.process_time();started=time.perf_counter();torch=runtime.torch
    train,test,distance=inputs(frame,seed,phase)
    clock=time.perf_counter();matrix=p12(frame.Sequence);feature_seconds=time.perf_counter()-clock
    a,b=matrix[train],matrix[test];y=frame.gbsa.iloc[train].to_numpy(float)
    torch.cuda.reset_peak_memory_stats()
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    begin.record()
    clock=time.perf_counter();model=runtime.estimator(seed)
    with torch.inference_mode():model.fit(a,y)
    torch.cuda.synchronize();fit_seconds=time.perf_counter()-clock
    recorder=Recorder(model)
    with torch.inference_mode():
        clock=time.perf_counter();prediction,views=recorder.predict(b,True)
        torch.cuda.synchronize();prediction_seconds=time.perf_counter()-clock
        timing={}
        if phase=="random":
            clock=time.perf_counter();single,_=recorder.predict(b[:1]);torch.cuda.synchronize()
            timing["warm_single_seconds"]=time.perf_counter()-clock
            clock=time.perf_counter();repeat,_=recorder.predict(b);torch.cuda.synchronize()
            timing["warm_401_seconds"]=time.perf_counter()-clock
            timing.update(single_batch_max_abs=float(abs(single[0]-prediction[0])),repeat_max_abs=float(np.max(abs(repeat-prediction))))
            if not np.allclose(single[0],prediction[0],atol=1e-4,rtol=1e-5) or not np.allclose(repeat,prediction,atol=1e-4,rtol=1e-5):
                raise ValueError("frozen_single_batch_repeat_contract")
    end.record();end.synchronize();gpu_seconds=begin.elapsed_time(end)/1000
    clock=time.perf_counter();state=fitted_state(model,seed,train,test)
    state_path=output/"models"/f"candidate_{seed}.joblib";state_path.parent.mkdir(exist_ok=True)
    joblib.dump(state,state_path,compress=3)
    np.savez_compressed(output/f"views_{seed}.npz",**views)
    io_seconds=time.perf_counter()-clock
    row=persist(output,frame,seed,phase,"T_TABICL_P12",train,test,distance,prediction,
        {"feature_seconds":feature_seconds,"fit_seconds":fit_seconds,"prediction_seconds":prediction_seconds,
         "total_seconds":feature_seconds+fit_seconds+prediction_seconds,**timing})
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    allocated=torch.cuda.max_memory_allocated()/2**30;reserved=torch.cuda.max_memory_reserved()/2**30
    save_json(output/f"candidate_resource_{seed}.json",{"seed":seed,"cpu_seconds":time.process_time()-cpu,
        "gpu_elapsed_seconds":gpu_seconds,"physical_wall_seconds":time.perf_counter()-started,"context_fits":1,
        "predict_calls":recorder.predict_calls,"logical_view_forwards":recorder.logical_views,
        "peak_allocated_gib":allocated,"peak_reserved_gib":reserved,"peak_rss_gib":peak,"artifact_write_seconds":io_seconds})
    recorder.close();del model,recorder;torch.cuda.empty_cache()
    if max(allocated,reserved)>24 or peak>16:raise RuntimeError("frozen_gpu_or_process_memory_budget")
    budget.check()
    return row


def main():
    parser=argparse.ArgumentParser()
    for name in ("plan","data","output","log-dir"):parser.add_argument("--"+name,required=True)
    parser.add_argument("--phase",choices=("random","motif"),required=True)
    parser.add_argument("--seed-start",type=int,required=True)
    parser.add_argument("--seeds",type=int,required=True)
    parser.add_argument("--workers",type=int,required=True)
    args=parser.parse_args();frozen=plan();spec=frozen["splits"]["development_"+args.phase]
    if (args.seed_start,args.seeds,args.workers)!=(spec["seed_start"],30,6):raise ValueError("frozen_development_budget")
    if (ROOT/args.plan).resolve()!=(ROOT/"configs/experiments/tabicl_round10_20261025/frozen_plan.json").resolve():raise ValueError("frozen_plan")
    frame=pd.read_csv(ROOT/args.data);output=Path(args.log_dir);output.mkdir(parents=True,exist_ok=True)
    budget=Budget();budget.check();seeds=list(range(args.seed_start,args.seed_start+30))
    from scripts.reproduction.tabicl_round10_20261025.model import Runtime
    clock=time.process_time();runtime=Runtime()
    save_json(output/"startup_resource.json",{"cpu_seconds":time.process_time()-clock,**runtime.startup})
    rows=[]
    stop=Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future=executor.submit(run_controls,seeds,args.phase,frame,output,args.workers,stop)
        try:
            for seed in seeds:
                if future.done():future.result()
                rows.append(candidate(seed,args.phase,frame,output,runtime))
                save_csv(output/"candidate_metrics.csv",pd.DataFrame(rows))
                print(json.dumps({"phase":args.phase,"candidate_contexts_complete":len(rows)}),flush=True)
            rows.extend(future.result())
        except Exception as error:
            stop.set()
            save_json(output/"execution_FAILED.json",{"reason":repr(error),"completed_candidate_contexts":len(rows)})
            raise
    save_csv(Path(args.output),pd.DataFrame(rows))
    save_json(output/"completion.json",{"status":"COMPLETE_DEVELOPMENT","rows":len(rows),"resource_totals":budget.check(),
        "confirmation_started":False,"algorithm_stage_authorized":False})


if __name__=="__main__":main()
