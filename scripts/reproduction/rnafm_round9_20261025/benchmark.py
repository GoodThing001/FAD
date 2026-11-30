"""Frozen nine-arm RNA-FM conditional ridge development and confirmation."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import joblib
from joblib import Parallel,delayed
import numpy as np
import pandas as pd
import psutil
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from scripts.reproduction.rnafm_round9_20261025.common import (
    ARMS,BLOCKS,LAMBDA,POSITIONS,fit_ridge,fit_transform,inner_splits,metrics,outer_split,
    p12,predict,save_csv,save_json,select_heads)


def baseline_fit(x,y,train,test,name,seed):
    from scripts.reproduction.refresh_benchmark_20261021 import make_model
    from sklearn.preprocessing import StandardScaler
    clock=time.perf_counter()
    active=np.flatnonzero(np.ptp(x[train],axis=0)>1e-10)
    scaler=StandardScaler().fit(x[train][:,active])
    a,b=scaler.transform(x[train][:,active]),scaler.transform(x[test][:,active])
    preparation=time.perf_counter()-clock
    model=make_model(name,seed)
    clock=time.perf_counter()
    model.fit(a,y[train])
    fit_seconds=time.perf_counter()-clock
    clock=time.perf_counter()
    output=np.asarray(model.predict(b),dtype=float)
    pred_seconds=time.perf_counter()-clock
    return output,{"preparation_seconds":preparation,"fit_seconds":fit_seconds,
                   "prediction_seconds":pred_seconds,"total_seconds":preparation+fit_seconds+pred_seconds}


def load_blocks(frame,cache_dir):
    manifest=json.loads((cache_dir.parent/"cache_manifest.json").read_text(encoding="utf-8"))
    if manifest["candidate_ids"]!=frame.candidate_id.tolist() or manifest["sequences"]!=frame.Sequence.tolist():
        raise ValueError("cache_candidate_alignment")
    clock=time.perf_counter()
    raw={"P12":p12(frame.Sequence)}
    construction=time.perf_counter()-clock
    raw.update({block:np.load(cache_dir/f"{block}.npy",mmap_mode="r") for block in BLOCKS})
    return raw,construction


def one_seed(seed,phase,frame,cache_dir,output,arm_ids):
    started=time.perf_counter()
    cells=output/"cells"
    cells.mkdir(exist_ok=True)
    if (output/f"seed_{seed}_complete.json").exists():
        return [json.loads((cells/f"{phase}_{seed}_{arm}.json").read_text(encoding="utf-8"))
                for arm in tuple(arm_ids)+("B_XGB","B_CAT","B_RF","B_FUSION")]
    raw,p12_seconds=load_blocks(frame,cache_dir)
    y=frame.gbsa.to_numpy(dtype=float)
    train,test=outer_split(frame.Sequence.tolist(),seed,phase)
    folds=inner_splits(frame.Sequence.tolist(),train,seed,phase)
    split={"seed":seed,"phase":phase,"train":train.tolist(),"test":test.tolist(),
           "inner_folds":[{"train":a.tolist(),"validation":b.tolist()} for a,b in folds]}
    save_json(output/f"split_{seed}.json",split)
    codes=raw["P12"].reshape(len(frame),12,4).argmax(axis=2)
    distance=np.rint(cdist(codes[test],codes[train],metric="hamming").min(axis=1)*12).astype(int)
    def persist(arm,prediction,row):
        if prediction is not None:
            filename=f"{phase}_{seed}_{arm}.csv"
            save_csv(cells/filename,pd.DataFrame({"canonical_index":test,
                "candidate_id":frame.candidate_id.iloc[test].to_numpy(),"truth":y[test],
                "prediction":prediction,"min_train_hamming":distance}))
            row.update(prediction_file=filename,**metrics(y[test],prediction,test,arm!="B_FUSION"))
        row.update(seed=seed,phase=phase,recipe_id=arm,n_train=len(train),n_test=len(test))
        save_json(cells/f"{phase}_{seed}_{arm}.json",row)
        return row
    selected,shared=select_heads(raw,y,folds,seed,arm_ids)
    for arm in arm_ids:
        save_json(cells/f"{phase}_{seed}_{arm}_selection.json",selected[arm])
    save_json(output/f"inner_transforms_{seed}.json",shared)
    full_transformed,transforms,full_seconds,errors={},{},{},{}
    needed=set(block for arm in arm_ids for block in ARMS[arm])
    for block in ("P12",)+BLOCKS:
        if block not in needed:
            continue
        try:
            a,b,state,seconds=fit_transform(raw[block],train,test,block!="P12",seed+500003)
            full_transformed[block]=(a,b)
            transforms[block]=state
            full_seconds[block]=seconds
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            errors[block]=str(error)
            full_seconds[block]=0.0
    rows=[]
    heads={}
    for arm in arm_ids:
        selection=selected[arm]
        common={"status":"FAILED","selection_file":f"{phase}_{seed}_{arm}_selection.json",
                "inner_transform_seconds":selection["inner_transform_seconds"],
                "inner_head_seconds":selection["inner_head_seconds"],
                "inner_search_seconds":selection["inner_transform_seconds"]+selection["inner_head_seconds"],
                "feature_construction_seconds":p12_seconds if "P12" in ARMS[arm] else 0.0}
        try:
            if selection["status"]!="PASS" or any(block in errors for block in ARMS[arm]):
                raise ValueError("incomplete_frozen_flow")
            index=selection["chosen_index"]
            a=np.concatenate([full_transformed[b][0] for b in ARMS[arm]],axis=1)
            b=np.concatenate([full_transformed[b][1] for b in ARMS[arm]],axis=1)
            head,fit_seconds=fit_ridge(a,y[train],LAMBDA[index])
            clock=time.perf_counter()
            prediction=predict(b,head)
            prediction_seconds=time.perf_counter()-clock
            if not np.isfinite(prediction).all():
                raise ValueError("nonfinite_outer_prediction")
            heads[arm]=head
            common.update(status="PASS",chosen_index=index,chosen_lambda=LAMBDA[index],
                final_transform_seconds=sum(full_seconds[part] for part in ARMS[arm]),
                final_fit_seconds=fit_seconds,prediction_seconds=prediction_seconds,
                score_unit="gbsa")
            common["total_cached_seconds"]=sum(common[k] for k in ("inner_search_seconds","feature_construction_seconds","final_transform_seconds","final_fit_seconds","prediction_seconds"))
            rows.append(persist(arm,prediction,common))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            common["reason"]=str(error)
            rows.append(persist(arm,None,common))
    bundle=output/"models"/f"seed_{seed}.joblib"
    bundle.parent.mkdir(exist_ok=True)
    clock=time.perf_counter()
    joblib.dump({"seed":seed,"phase":phase,"train":train,"test":test,"transforms":transforms,
                 "heads":heads,"parts":{arm:ARMS[arm] for arm in arm_ids}},bundle,compress=0)
    serialize_seconds=time.perf_counter()-clock
    from scripts.reproduction.refresh_features_20261021 import sequence_blocks
    clock=time.perf_counter()
    blocks,_=sequence_blocks(frame.Sequence)
    feature_seconds=time.perf_counter()-clock
    features={"B_XGB":(raw["P12"],"XGB"),"B_CAT":(np.concatenate((blocks["P"],blocks["E"]),1),"CatBoost"),
              "B_RF":(np.concatenate((blocks["P"],blocks["K"],blocks["E"]),1),"RF")}
    predictions={}
    baseline_rows=[]
    for arm,(matrix,name) in features.items():
        prediction,cost=baseline_fit(matrix,y,train,test,name,seed)
        predictions[arm]=prediction
        baseline_rows.append(persist(arm,prediction,{"status":"PASS","score_unit":"gbsa",**cost}))
    clock=time.perf_counter()
    fusion=sum(rankdata(predictions[arm])/len(test) for arm in ("B_XGB","B_CAT","B_RF"))/3
    rank_seconds=time.perf_counter()-clock
    baseline_rows.append(persist("B_FUSION",fusion,{"status":"PASS","score_unit":"normalized_rank",
        "feature_seconds":feature_seconds,"member_seconds":sum(r["total_seconds"] for r in baseline_rows),
        "rank_seconds":rank_seconds,"total_seconds":feature_seconds+sum(r["total_seconds"] for r in baseline_rows)+rank_seconds}))
    rows.extend(baseline_rows)
    import resource
    rss=psutil.Process().memory_info().rss/2**30
    peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    if peak_rss>16:
        raise RuntimeError("frozen_cpu_memory_budget")
    save_json(output/f"seed_{seed}_complete.json",{"seed":seed,"rows":len(rows),
        "failed_rows":sum(row["status"]!="PASS" for row in rows),"physical_wall_seconds":time.perf_counter()-started,
        "artifact_write_seconds":serialize_seconds,"rss_gib":rss,"peak_rss_gib":peak_rss,
        "inner_ridge_fits":len(arm_ids)*4*3,"final_ridge_fits":len(heads),"fixed_member_fits":3,
        "pca_fits":4*sum(block!="P12" for block in needed),
        "physical_inner_transform_seconds":shared["physical_inner_transform_seconds"],
        "physical_final_transform_seconds":sum(full_seconds.values())})
    return rows


def main():
    parser=argparse.ArgumentParser()
    for key in ("plan","data","cache","phase","output","log-dir"):
        parser.add_argument("--"+key,required=True)
    parser.add_argument("--seed-start",type=int,required=True)
    parser.add_argument("--seeds",type=int,required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--promoted")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    plan=json.loads((ROOT/args.plan).read_text(encoding="utf-8"))
    if args.workers>7 or args.workers<1:
        raise ValueError("frozen_worker_budget")
    phase_key="conditional_confirmation_random" if args.promoted else "development_"+args.phase
    spec=plan["splits"][phase_key]
    if not args.smoke and (args.seed_start!=spec["seed_start"] or args.seeds!=spec["seed_count"]):
        raise ValueError("frozen_seed_contract")
    arm_ids=tuple(ARMS)
    if args.promoted:
        if args.promoted not in ("P12_PT_ORDERED","P12_PT_POOL"):
            raise ValueError("ineligible_confirmation_arm")
        arm_ids=(args.promoted,"H_P12",args.promoted.replace("_PT_","_RND_"))
    frame=pd.read_csv(ROOT/args.data)
    if len(frame)!=2004 or not frame.Sequence.is_unique or not frame.Sequence.str.len().eq(149).all():
        raise ValueError("active_data_contract")
    output=ROOT/args.log_dir
    output.mkdir(parents=True,exist_ok=True)
    save_json(output/"execution_environment.json",{name:importlib.metadata.version(name) for name in ("numpy","scipy","scikit-learn","torch","xgboost","catboost")})
    started=time.perf_counter()
    clock_file=ROOT/"reports/rnafm_round9_20261025/stage_clock.json"
    clock=json.loads(clock_file.read_text(encoding="utf-8")) if clock_file.exists() else {}
    stage="confirmation" if args.promoted else "development"
    if stage not in clock:
        clock[stage]=time.time()
        save_json(clock_file,clock)
    all_rows=[]
    seeds=list(range(args.seed_start,args.seed_start+args.seeds))
    for offset in range(0,len(seeds),args.workers):
        rows=Parallel(n_jobs=args.workers)(delayed(one_seed)(seed,args.phase,frame,ROOT/args.cache,output,arm_ids) for seed in seeds[offset:offset+args.workers])
        all_rows.extend(row for chunk in rows for row in chunk)
        save_csv(ROOT/args.output,pd.DataFrame(all_rows))
        save_json(output/"progress.json",{"completed_seeds":len(all_rows)//(len(arm_ids)+4),"expected_seeds":args.seeds,
            "rows":len(all_rows),"failed_rows":sum(row["status"]!="PASS" for row in all_rows)})
        print(json.dumps({"phase":args.phase,"rows":len(all_rows)}),flush=True)
        if time.time()-clock[stage]>8*3600:
            raise RuntimeError("frozen_stage_wall_budget")
    return 0 if all(row["status"]=="PASS" for row in all_rows) else 2


if __name__=="__main__":
    raise SystemExit(main())
