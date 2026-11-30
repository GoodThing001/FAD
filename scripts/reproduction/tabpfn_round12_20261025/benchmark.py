"""Two fixed TabPFN inputs and five unchanged reference outputs on shared splits."""
from __future__ import annotations
import argparse
import gc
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
from sklearn.preprocessing import StandardScaler
from scripts.reproduction.tabpfn_round12_20261025.common import (
    ID,ARMS,MEMBERS,FUSIONS,PLAN_PATH,Budget,fusion,logical_cost,metrics,p12,plan,save_csv,save_json)
from scripts.reproduction.tabicl_round10_20261025.benchmark import inputs


def persist(out,frame,phase,seed,arm,train,test,distance,pred,extra):
    name=f"{phase}_{seed}_{arm}"
    data=pd.DataFrame({"canonical_index":test,"candidate_id":frame.candidate_id.iloc[test].to_numpy(),
        "truth":frame.gbsa.iloc[test].to_numpy(float),"prediction":pred,"min_train_hamming":distance})
    if not np.isfinite(pred).all():raise ValueError("nonfinite_prediction")
    save_csv(out/"cells"/(name+".csv"),data)
    row={"phase":phase,"seed":seed,"recipe_id":arm,"status":"PASS","n_train":len(train),"n_test":len(test),
        "score_unit":"normalized_rank" if arm in FUSIONS else "gbsa","prediction_file":name+".csv",
        **extra,**metrics(data.truth.to_numpy(),pred,test,arm not in FUSIONS)}
    save_json(out/"cells"/(name+".json"),row)
    return row


def trees(seed,phase,frame,out):
    budget=Budget();budget.check();started=time.perf_counter();cpu=time.process_time()
    from scripts.reproduction.refresh_benchmark_20261021 import make_model
    from scripts.reproduction.refresh_features_20261021 import sequence_blocks
    try:
        train,test,distance=inputs(frame,seed,phase)
        save_json(out/f"split_{seed}.json",{"phase":phase,"seed":seed,"train":train.tolist(),"test":test.tolist()})
        clock=time.perf_counter();compact=p12(frame.Sequence);p12_seconds=time.perf_counter()-clock
        clock=time.perf_counter();blocks,_=sequence_blocks(frame.Sequence);sequence_seconds=time.perf_counter()-clock
        matrices={"B_XGB":compact};features={"sequence":sequence_seconds,"P12_physical":p12_seconds}
        for arm,key in (("B_CAT","PE"),("B_RF","PKE")):
            clock=time.perf_counter();matrices[arm]=np.concatenate([blocks[k] for k in key],1)
            features["assembly_"+arm]=time.perf_counter()-clock
        y=frame.gbsa.to_numpy(float);states={};cold={};rows=[]
        for arm,family in (("B_XGB","XGB"),("B_CAT","CatBoost"),("B_RF","RF")):
            matrix=matrices[arm];clock=time.perf_counter()
            active=np.flatnonzero(np.ptp(matrix[train],axis=0)>1e-10)
            scaler=StandardScaler().fit(matrix[train][:,active]);a=scaler.transform(matrix[train][:,active]);b=scaler.transform(matrix[test][:,active])
            preprocessing=time.perf_counter()-clock
            clock=time.perf_counter();model=make_model(family,seed);model.fit(a,y[train]);fit_seconds=time.perf_counter()-clock
            clock=time.perf_counter();pred=np.asarray(model.predict(b),float);pred_seconds=time.perf_counter()-clock
            cold[arm]=preprocessing+fit_seconds+pred_seconds
            states[arm]={"active":active,"scaler":scaler,"model":model,"family":family}
            rows.append(persist(out,frame,phase,seed,arm,train,test,distance,pred,{"preprocessing_seconds":preprocessing,
                "fit_seconds":fit_seconds,"prediction_seconds":pred_seconds,"member_cold_seconds":cold[arm]}))
        warm_features={};warm={};query_predictions={}
        if phase=="random":
            query=frame.Sequence.iloc[test];clock=time.perf_counter();query_compact=p12(query);warm_features["P12_physical"]=time.perf_counter()-clock
            clock=time.perf_counter();query_blocks,_=sequence_blocks(query);warm_features["sequence"]=time.perf_counter()-clock
            query_matrices={"B_XGB":query_compact}
            for arm,key in (("B_CAT","PE"),("B_RF","PKE")):
                clock=time.perf_counter();query_matrices[arm]=np.concatenate([query_blocks[k] for k in key],1)
                warm_features["assembly_"+arm]=time.perf_counter()-clock
            for arm in ("B_XGB","B_CAT","B_RF"):
                clock=time.perf_counter();state=states[arm]
                query_predictions[arm]=np.asarray(state["model"].predict(state["scaler"].transform(query_matrices[arm][:,state["active"]])),float)
                warm[arm]=time.perf_counter()-clock
            np.savez_compressed(out/f"tree_warm_{seed}.npz",**query_predictions)
        path=out/"models"/f"controls_{seed}.joblib";path.parent.mkdir(exist_ok=True)
        clock=time.perf_counter();joblib.dump({"seed":seed,"train":train,"test":test,"members":states},path,compress=3)
        io_seconds=time.perf_counter()-clock
        save_json(out/f"tree_costs_{seed}.json",{"features":features,"cold_members":cold,"warm_features":warm_features,"warm_members":warm})
        save_json(out/f"tree_resource_{seed}.json",{"seed":seed,"cpu_seconds":time.process_time()-cpu,"physical_wall_seconds":time.perf_counter()-started,
            "tree_fits":3,"tree_predict_calls":6 if phase=="random" else 3,"artifact_write_seconds":io_seconds,
            "peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
        budget.check();return rows
    except Exception as error:
        save_json(out/f"tree_{seed}_FAILED.json",{"seed":seed,"reason":repr(error)});raise


def tree_batch(seeds,phase,frame,out,stop):
    rows=[]
    with Parallel(n_jobs=6,backend="loky",inner_max_num_threads=1) as parallel:
        for start in range(0,len(seeds),6):
            if stop.is_set():raise RuntimeError("stop_after_failed_member")
            batch=parallel(delayed(trees)(seed,phase,frame,out) for seed in seeds[start:start+6])
            rows.extend(row for current in batch for row in current)
            save_csv(out/"tree_metrics.csv",pd.DataFrame(rows))
    return rows


def tabicl(seed,phase,frame,out,runtime):
    from scripts.reproduction.tabicl_round10_20261025.model import Recorder,fitted_state
    budget=Budget();budget.check();cpu=time.process_time();started=time.perf_counter();torch=runtime.torch
    train,test,distance=inputs(frame,seed,phase)
    clock=time.perf_counter();matrix=p12(frame.Sequence);feature_seconds=time.perf_counter()-clock
    torch.cuda.reset_peak_memory_stats();start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);start.record()
    clock=time.perf_counter();a,b=matrix[train],matrix[test];model=runtime.estimator(seed)
    with torch.inference_mode():model.fit(a,frame.gbsa.iloc[train].to_numpy(float))
    torch.cuda.synchronize();fit_seconds=time.perf_counter()-clock
    recorder=Recorder(model)
    with torch.inference_mode():
        clock=time.perf_counter();prediction,views=recorder.predict(b,True);torch.cuda.synchronize();pred_seconds=time.perf_counter()-clock
        warm={}
        if phase=="random":
            clock=time.perf_counter();query=p12(frame.Sequence.iloc[test]);warm["warm_p12_seconds"]=time.perf_counter()-clock
            clock=time.perf_counter();repeated,_=recorder.predict(query);torch.cuda.synchronize();warm["warm_member_seconds"]=time.perf_counter()-clock
            if not np.allclose(repeated,prediction,atol=1e-4,rtol=1e-5):raise ValueError("warm_prediction_consistency")
            np.save(out/f"tabicl_warm_{seed}.npy",repeated)
    end.record();end.synchronize()
    clock=time.perf_counter();path=out/"models"/f"candidate_{seed}.joblib";path.parent.mkdir(exist_ok=True)
    joblib.dump(fitted_state(model,seed,train,test),path,compress=3);np.savez_compressed(out/f"views_{seed}.npz",**views)
    io_seconds=time.perf_counter()-clock
    row=persist(out,frame,phase,seed,"T_TABICL",train,test,distance,prediction,{"p12_feature_seconds":feature_seconds,
        "fit_seconds":fit_seconds,"prediction_seconds":pred_seconds,"member_cold_seconds":fit_seconds+pred_seconds,**warm})
    save_json(out/f"tabicl_resource_{seed}.json",{"seed":seed,"cpu_seconds":time.process_time()-cpu,
        "physical_wall_seconds":time.perf_counter()-started,"gpu_elapsed_seconds":start.elapsed_time(end)/1000,
        "context_fits":1,"predict_calls":recorder.predict_calls,"logical_views":recorder.logical_views,
        "artifact_write_seconds":io_seconds,"peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30})
    recorder.close();del recorder,model;torch.cuda.empty_cache();budget.check()
    return row


def tabpfn(seed,phase,frame,out,runtime,arm):
    from scripts.reproduction.tabpfn_round12_20261025.model import representation,subset,validate_fit,fitted_state,Recorder,cache_statistics,same_statistics
    import gc
    budget=Budget();budget.check();cpu=time.process_time();started=time.perf_counter();torch=runtime.torch
    train,test,distance=inputs(frame,seed,phase)
    clock=time.perf_counter();matrix=representation(frame.Sequence.tolist(),arm);feature_seconds=time.perf_counter()-clock
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);start.record()
    clock=time.perf_counter();model=runtime.estimator(seed,arm)
    with torch.inference_mode():model.fit(subset(matrix,train),frame.gbsa.iloc[train].to_numpy(float))
    torch.cuda.synchronize();fit_seconds=time.perf_counter()-clock
    validate_fit(model,subset(matrix,train),frame.gbsa.iloc[train].to_numpy(float))
    before=cache_statistics(model);recorder=Recorder(model)
    with torch.inference_mode():
        clock=time.perf_counter();prediction=recorder.predict(subset(matrix,test));torch.cuda.synchronize();pred_seconds=time.perf_counter()-clock
        warm={}
        if phase=="random":
            clock=time.perf_counter();query=representation(frame.Sequence.iloc[test].tolist(),arm);warm["warm_p12_seconds"]=time.perf_counter()-clock
            clock=time.perf_counter();repeated=recorder.predict(query);torch.cuda.synchronize();warm["warm_member_seconds"]=time.perf_counter()-clock
            if not np.allclose(repeated,prediction,atol=1e-4,rtol=1e-5):raise ValueError("warm_tabpfn_prediction")
            np.save(out/f"pfn_warm_{seed}_{arm}.npy",repeated)
    end.record();end.synchronize()
    if not same_statistics(before,cache_statistics(model)):raise ValueError("query_changed_training_feature_statistics")
    recorder.close()
    clock=time.perf_counter();path=out/"models"/f"pfn_{seed}_{arm}.joblib";path.parent.mkdir(exist_ok=True)
    joblib.dump(fitted_state(model,seed,arm,train,test),path,compress=3);io_seconds=time.perf_counter()-clock
    row=persist(out,frame,phase,seed,arm,train,test,distance,prediction,{"p12_feature_seconds":feature_seconds,
        "fit_seconds":fit_seconds,"prediction_seconds":pred_seconds,"member_cold_seconds":fit_seconds+pred_seconds,
        "training_statistics_unchanged_after_query":True,**warm})
    ledger={"seed":seed,"arm":arm,"cpu_seconds":time.process_time()-cpu,"physical_wall_seconds":time.perf_counter()-started,
        "gpu_elapsed_seconds":start.elapsed_time(end)/1000,"tabpfn_context_fits":1,"tabpfn_context_views":8,
        "tabpfn_predict_calls":recorder.calls,"tabpfn_logical_views":recorder.views,"artifact_write_seconds":io_seconds,
        "peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30}
    save_json(out/f"pfn_{seed}_{arm}_resource.json",ledger)
    if ledger['physical_wall_seconds']>600:raise RuntimeError("frozen_single_unit_budget")
    del recorder,model;gc.collect();torch.cuda.empty_cache();budget.check()
    return row


def finalize(seed,phase,frame,out):
    train,test,distance=inputs(frame,seed,phase)
    records={arm:json.loads((out/f"cells/{phase}_{seed}_{arm}.json").read_text()) for arm in MEMBERS}
    frames={arm:pd.read_csv(out/"cells"/row["prediction_file"],float_precision="round_trip") for arm,row in records.items()}
    tree=json.loads((out/f"tree_costs_{seed}.json").read_text())
    features={**tree["features"],"P12":records["T_TABICL"]["p12_feature_seconds"],"C12":records["T_PFN_C12"]["p12_feature_seconds"]}
    cold={**tree["cold_members"],**{a:records[a]["member_cold_seconds"] for a in MEMBERS[:3]}}
    warm_frames={};warm_features={};warm_members={}
    if phase=="random":
        warm_features={**tree["warm_features"],"P12":records["T_TABICL"]["warm_p12_seconds"],"C12":records["T_PFN_C12"]["warm_p12_seconds"]}
        warm_members={**tree["warm_members"],**{a:records[a]["warm_member_seconds"] for a in MEMBERS[:3]}}
        with np.load(out/f"tree_warm_{seed}.npz") as saved:
            for arm in MEMBERS:
                warm_frames[arm]=frames[arm].copy()
                warm_frames[arm]["prediction"]=np.load(out/f"tabicl_warm_{seed}.npy") if arm=="T_TABICL" else np.load(out/f"pfn_warm_{seed}_{arm}.npy") if arm.startswith("T_PFN") else saved[arm]
    rows=[]
    for arm in ARMS:
        if arm in FUSIONS:
            clock=time.perf_counter();pred=fusion(frames,arm);rank_seconds=time.perf_counter()-clock
            row=persist(out,frame,phase,seed,arm,train,test,distance,pred,{})
        else:row=records[arm];rank_seconds=0.0
        row.update(logical_cost(arm,features,cold,rank_seconds))
        if phase=="random":
            rank_warm=0.0
            if arm in FUSIONS:
                clock=time.perf_counter();warm_pred=fusion(warm_frames,arm);rank_warm=time.perf_counter()-clock
                np.save(out/f"warm_{seed}_{arm}.npy",warm_pred)
            warm_cost=logical_cost(arm,warm_features,warm_members,rank_warm)
            row.update(warm_full401_seconds=warm_cost["total_seconds"],warm_feature_seconds=warm_cost["feature_seconds"],
                warm_members_seconds=warm_cost["member_seconds"],warm_rank_seconds=rank_warm)
        save_json(out/f"cells/{phase}_{seed}_{arm}.json",row);rows.append(row)
    save_json(out/f"cost_inputs_{seed}.json",{"cold_features":features,"cold_member_seconds":cold,
        "warm_features":warm_features,"warm_member_seconds":warm_members,
        "P12_source":"same observed TabICL P12 construction charge used once in every logical flow requiring P12; duplicated physical CPU assembly remains in resource ledger"})
    save_json(out/f"seed_{seed}_complete.json",{"rows":7,"status":"PASS"})
    return rows


def main():
    parser=argparse.ArgumentParser()
    for key in ("plan","data","output","log-dir"):parser.add_argument("--"+key,required=True)
    parser.add_argument("--phase",choices=("random","motif"),required=True)
    parser.add_argument("--seed-start",type=int,required=True);parser.add_argument("--seeds",type=int,required=True);parser.add_argument("--workers",type=int,required=True)
    args=parser.parse_args();spec=plan()["splits"]["development_"+args.phase]
    if (args.seed_start,args.seeds,args.workers)!=(spec["seed_start"],30,6) or (ROOT/args.plan).resolve()!=PLAN_PATH.resolve():raise ValueError("frozen_development_configuration")
    frame=pd.read_csv(ROOT/args.data);out=Path(args.log_dir);out.mkdir(parents=True,exist_ok=True)
    budget=Budget();budget.check();seeds=list(range(args.seed_start,args.seed_start+30))
    from scripts.reproduction.tabicl_round10_20261025.model import Runtime
    from scripts.reproduction.tabpfn_round12_20261025.model import Runtime as PFNRuntime
    cpu=time.process_time();runtime=Runtime();pfn_runtime=PFNRuntime();save_json(out/"startup_resource.json",{"cpu_seconds":time.process_time()-cpu,**runtime.startup,"tabpfn_startup":pfn_runtime.startup})
    stop=Event();member_rows=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(tree_batch,seeds,args.phase,frame,out,stop)
        try:
            for seed in seeds:
                if future.done():future.result()
                unit="T_TABICL"
                member_rows.append(tabicl(seed,args.phase,frame,out,runtime))
                gc.collect();runtime.torch.cuda.empty_cache()
                for arm in ("T_PFN_P12","T_PFN_C12"):
                    unit=arm
                    member_rows.append(tabpfn(seed,args.phase,frame,out,pfn_runtime,arm))
                save_csv(out/"tabicl_metrics.csv",pd.DataFrame(member_rows))
                print(json.dumps({"phase":args.phase,"foundation_outputs_complete":len(member_rows)}),flush=True)
            future.result()
        except Exception as error:
            stop.set();save_json(out/"execution_FAILED.json",{"reason":repr(error),"seed":seed,"unit":unit,"phase":args.phase});raise
    cpu=time.process_time();rows=[]
    for seed in seeds:rows.extend(finalize(seed,args.phase,frame,out))
    save_json(out/"aggregation_resource.json",{"cpu_seconds":time.process_time()-cpu})
    save_csv(Path(args.output),pd.DataFrame(rows));save_json(out/"completion.json",{"status":"COMPLETE_DEVELOPMENT","rows":len(rows),
        "resource_totals":budget.check(),"confirmation_started":False,"algorithm_stage_authorized":False})


if __name__=="__main__":main()
