"""Independent cache, fold, ridge-selection, prediction, and timing audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr,rankdata
from sklearn.model_selection import GroupShuffleSplit,KFold,train_test_split

ROOT=Path(__file__).resolve().parents[1]
PLAN=json.loads((ROOT/"configs/experiments/rnafm_round9_20261025/frozen_plan.json").read_text(encoding="utf-8"))
LAMBDA=[.001,.01,.1,1.0]
PARTS={arm["id"]:arm["features"] for arm in PLAN["controlled_arms"]}


def require(condition,message):
    if not condition:
        raise AssertionError(message)


def close(a,b,label,tolerance=1e-8):
    require(np.allclose(a,b,atol=tolerance,rtol=tolerance),label)


def rho(y,p):
    return 0.0 if np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0])


def decision(y,p,index,energy):
    true=np.lexsort((index,np.round(y,12)))
    predicted=np.lexsort((index,np.round(p,12)))
    k=int(np.ceil(len(y)/10))
    result={"spearman":rho(y,p),"top10_recall":len(set(true[:k]) & set(predicted[:k]))/k,
            "best10_regret":float(y[predicted[:10]].min()-y.min())}
    if energy:
        result.update(mae=float(abs(y-p).mean()),rmse=float(np.sqrt(np.mean((y-p)**2))))
    return result


def matrices(frame):
    location=ROOT/"runs/rnafm_round9_20261025_cache/checkpoints/cache"
    codes=np.array([["ACGU".index(s[p-1]) for p in PLAN["dataset"]["positions_1_based"]] for s in frame.Sequence])
    raw={"P12":np.eye(4)[codes].reshape(len(codes),48)}
    for kind in ("pretrained","random"):
        for view in ("ORDERED","FRAGMENT_POOL"):
            raw[kind+"_"+view]=np.load(location/f"{kind}_{view}.npy",mmap_mode="r")
    return raw,codes


def transform(x,state):
    result=(np.asarray(x[:,state["active"]],dtype=float)-state["mean"])/state["scale"]
    if "components" in state:
        result=(result-state["pca_mean"])@state["components"].T
        result=(result-state["pc_mean"])/state["pc_scale"]
    return result/np.sqrt(state["dimension"])


def audit_cache(run,frame):
    manifest=json.loads((run/"checkpoints/cache_manifest.json").read_text(encoding="utf-8"))
    require(manifest["status"]=="COMPLETE" and manifest["label_values_used"] is False,"cache status")
    require(manifest["candidate_ids"]==frame.candidate_id.tolist() and manifest["sequences"]==frame.Sequence.tolist(),"cache alignment")
    require(manifest["weight_sha256"]==PLAN["encoder"]["public_weight_sha256"] and
            manifest["source_commit"]==PLAN["encoder"]["source_commit"],"cache public source identity")
    raw,_=matrices(frame)
    for kind in ("pretrained","random"):
        a,b=raw[kind+"_ORDERED"],raw[kind+"_FRAGMENT_POOL"]
        require(a.shape==(2004,7680) and b.shape==(2004,1280),"cache dimensions")
        require(a.dtype==np.float32 and b.dtype==np.float32 and np.isfinite(a).all() and np.isfinite(b).all(),"cache dtype/finiteness")
        tokens=a.reshape(2004,12,640)
        pooled=np.concatenate((tokens[:,:5].mean(1),tokens[:,5:].mean(1)),1)
        close(pooled,b,"fragment pooling",2e-6)
    require(not np.array_equal(raw["pretrained_ORDERED"],raw["random_ORDERED"]),"random and pretrained representations identical")
    import torch
    import argparse as argparse_module
    sys.path.insert(0,str(ROOT/PLAN["encoder"]["source_path"]))
    import fm
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.serialization.safe_globals([argparse_module.Namespace]):
        model,alphabet=fm.pretrained.rna_fm_t12(str(ROOT/PLAN["encoder"]["weight_path"]))
    architecture=model.args
    sample=np.array([0,501,1001,2003])
    _,_,tokens=alphabet.get_batch_converter()([(str(i),frame.Sequence.iloc[i]) for i in sample])
    for kind in ("pretrained","random"):
        if kind=="random":
            del model
            torch.cuda.empty_cache()
            torch.manual_seed(20261025)
            model=fm.BioBertModel(architecture,alphabet)
        model.requires_grad_(False).eval().to("cuda:0")
        with torch.inference_mode():
            result=model(tokens.to("cuda:0"),repr_layers=[12],return_contacts=False)["representations"][12]
        ordered=result[:,PLAN["dataset"]["positions_1_based"],:].reshape(4,7680).cpu().numpy()
        close(ordered,raw[kind+"_ORDERED"][sample],"direct official sample forward",1e-5)
    cost=pd.read_csv(run/"metrics.csv")
    require(len(cost)==2 and set(cost.encoder)=={"pretrained","random"},"extraction cost rows")
    for row in cost.itertuples():
        require(row.n_sequences==2004 and row.forward_batches==501 and row.peak_allocated_gib<24,"extraction resource budget")
    return {"cache_rows":2004,"matrices":4,"direct_official_sample_rows_per_encoder":4,"training_performed":False}


def audit_benchmark(run,frame):
    args=json.loads((run/"config.json").read_text(encoding="utf-8"))["arguments"]
    start,count,phase=args["seed-start"],args["seeds"],args["phase"]
    spec=PLAN["splits"]["conditional_confirmation_random" if args.get("promoted") else "development_"+phase]
    require(start==spec["seed_start"] and count==spec["seed_count"],"formal seed range")
    expected_arms=list(PARTS) if not args.get("promoted") else [args["promoted"],"H_P12",args["promoted"].replace("_PT_","_RND_")]
    all_arms=expected_arms+["B_XGB","B_CAT","B_RF","B_FUSION"]
    summary=pd.read_csv(run/"metrics.csv",float_precision="round_trip")
    require(len(summary)==count*len(all_arms) and set(summary.status)=={"PASS"},"complete result cells")
    environment=json.loads((run/"checkpoints/execution_environment.json").read_text(encoding="utf-8"))
    locked=json.loads((ROOT/"configs/experiments/rnafm_round9_20261025/environment_lock.json").read_text(encoding="utf-8"))["packages"]
    require(all(value==locked[name] for name,value in environment.items()),"frozen environment")
    raw,codes=matrices(frame)
    y=frame.gbsa.to_numpy(dtype=float)
    groups=frame.Sequence.str[114:119].to_numpy()
    outer_count=inner_count=0
    for seed in range(start,start+count):
        output=run/"checkpoints"
        saved=json.loads((output/f"split_{seed}.json").read_text(encoding="utf-8"))
        if phase=="random":
            train,test=train_test_split(np.arange(len(frame)),test_size=.2,random_state=seed)
        else:
            train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(np.arange(len(frame)),groups=groups))
        require(saved["train"]==train.tolist() and saved["test"]==test.tolist(),"exact outer split")
        folds=[(np.array(f["train"]),np.array(f["validation"])) for f in saved["inner_folds"]]
        require(len(folds)==3 and sum(len(b) for _,b in folds)==len(train) and set(np.concatenate([b for _,b in folds]))==set(train),"inner coverage")
        for a,b in folds:
            require(set(a).isdisjoint(b) and set(a)|set(b)==set(train),"inner train/validation membership")
            if phase=="motif":
                require(set(groups[a]).isdisjoint(groups[b]),"inner motif leakage")
        if phase=="random":
            exact=[(train[a],train[b]) for a,b in KFold(3,shuffle=True,random_state=seed+400000).split(train)]
            require(all(np.array_equal(a,c) and np.array_equal(b,d) for (a,b),(c,d) in zip(folds,exact)),"exact random inner split")
        if phase=="motif":
            require(set(groups[train]).isdisjoint(groups[test]),"outer motif leakage")
        transform_records=json.loads((output/f"inner_transforms_{seed}.json").read_text(encoding="utf-8"))["transforms"]
        for fold,(a,b) in zip(transform_records,folds):
            for record in fold.values():
                require(record["status"]=="PASS" and record["training_indices"]==a.tolist(),"training-local preprocessing records")
        bundle=joblib.load(output/"models"/f"seed_{seed}.joblib")
        require(bundle["train"].tolist()==train.tolist() and bundle["test"].tolist()==test.tolist(),"model split")
        transformed={}
        for block,state in bundle["transforms"].items():
            current=np.asarray(raw[block][train],dtype=float)
            active=np.flatnonzero(np.ptp(current,axis=0)>1e-12)
            require(np.array_equal(active,state["active"]) and state["train_indices"]==train.tolist(),"outer active columns/training rows")
            current=current[:,active]
            close(current.mean(0),state["mean"],"training scaler mean")
            variance=current.var(0)
            close(np.sqrt(variance),state["scale"],"training scaler scale")
            if block!="P12":
                require(state["components"].shape==(64,len(active)) and state["pca_random_state"]==seed+500003,"PCA contract")
                scaled=(current-state["mean"])/state["scale"]
                close(scaled.mean(0),state["pca_mean"],"training PCA center")
                pc=(scaled-state["pca_mean"])@state["components"].T
                close(pc.mean(0),state["pc_mean"],"training PC center")
                close(pc.std(0),state["pc_scale"],"training PC scale")
                close(state["components"]@state["components"].T,np.eye(64),"PCA orthogonality")
            transformed[block]=transform(raw[block][test],state)
        predictions={}
        distance=np.rint(cdist(codes[test],codes[train],metric="hamming").min(1)*12).astype(int)
        for arm in all_arms:
            cell=json.loads((output/"cells"/f"{phase}_{seed}_{arm}.json").read_text(encoding="utf-8"))
            require(cell["status"]=="PASS" and cell["seed"]==seed and cell["recipe_id"]==arm,"cell identity/status")
            pred=pd.read_csv(output/"cells"/cell["prediction_file"],float_precision="round_trip")
            require(pred.canonical_index.tolist()==test.tolist() and pred.candidate_id.tolist()==frame.candidate_id.iloc[test].tolist(),"prediction alignment")
            close(pred.truth,y[test],"original test truth")
            require(pred.min_train_hamming.tolist()==distance.tolist(),"nearest training distance")
            p=pred.prediction.to_numpy()
            require(np.isfinite(p).all(),"finite predictions")
            predictions[arm]=p
            if arm=="B_FUSION":
                p=sum(rankdata(predictions[name])/len(test) for name in ("B_XGB","B_CAT","B_RF"))/3
                close(pred.prediction,p,"fusion reconstruction",1e-12)
            for key,value in decision(y[test],p,test,arm!="B_FUSION").items():
                close(cell[key],value,"outer metric "+key)
                row=summary[(summary.seed==seed)&(summary.recipe_id==arm)]
                require(len(row)==1,"summary unique cell")
                close(row.iloc[0][key],value,"summary metric "+key)
            outer_count+=1
            if arm not in expected_arms:
                continue
            selection=json.loads((output/"cells"/cell["selection_file"]).read_text(encoding="utf-8"))
            require(selection["status"]=="PASS" and len(selection["grid"])==4,"full frozen lambda grid")
            means=[]
            for i,setting in enumerate(selection["grid"]):
                require(setting["lambda"]==LAMBDA[i] and setting["setting_index"]==i and len(setting["folds"])==3,"lambda order")
                values=[]
                for record,(a,b) in zip(setting["folds"],folds):
                    require(record["status"]=="PASS","failed lambda cannot be discarded")
                    inner=np.asarray(record["validation_prediction"])
                    require(len(inner)==len(b) and np.isfinite(inner).all(),"inner prediction shape")
                    value=rho(y[b],inner)
                    close(record["spearman"],value,"inner Spearman")
                    close(record["alpha"],len(a)*LAMBDA[i],"training-size ridge penalty")
                    values.append(value)
                    inner_count+=1
                close(setting["mean_spearman"],np.mean(values),"inner mean")
                means.append(np.mean(values))
            chosen=0
            for i in range(1,4):
                if means[i]>means[chosen]+1e-12:
                    chosen=i
            require(selection["chosen_index"]==cell["chosen_index"]==chosen,"inner chosen lambda")
            head=bundle["heads"][arm]
            close(head["alpha"],len(train)*LAMBDA[chosen],"outer ridge penalty")
            x=np.concatenate([transformed[block] for block in PARTS[arm]],1)
            close(x@head["coef"]+head["intercept"],pred.prediction,"saved head prediction")
            expected=sum(cell[k] for k in ("inner_search_seconds","feature_construction_seconds","final_transform_seconds","final_fit_seconds","prediction_seconds"))
            close(expected,cell["total_cached_seconds"],"complete candidate cost")
            close(selection["inner_head_seconds"],sum(record["fit_seconds"]+record["prediction_seconds"]
                  for setting in selection["grid"] for record in setting["folds"]),"full inner search cost")
        ledger=json.loads((output/f"seed_{seed}_complete.json").read_text(encoding="utf-8"))
        require(ledger["inner_ridge_fits"]==len(expected_arms)*12 and ledger["final_ridge_fits"]==len(expected_arms)
                and ledger["fixed_member_fits"]==3 and ledger["peak_rss_gib"]<=16,"fit/resource budget")
    return {"outer_prediction_cells":outer_count,"inner_prediction_cells":inner_count,"seeds":count,
            "phase":phase,"all_grid_settings_audited":True,"saved_transform_predictions_reproduced":True}


def audit_timing(run):
    table=pd.read_csv(run/"metrics.csv")
    require(set(table.status)=={"PASS"} and set(table.n_candidates)=={401} and set(table.forward_batches)=={101},"timing batch contract")
    require(not table.representation_cache_used.any() and not table.label_values_used.any(),"timing cache/label isolation")
    require((table.warm_401_seconds>0).all() and (table.single_seconds>0).all(),"positive end-to-end cost")
    return {"timing_cells":len(table),"uncached_encoder_included":True,"label_values_used":False}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run_id")
    args=parser.parse_args()
    started=time.perf_counter()
    run=ROOT/"runs"/args.run_id
    require((run/"DONE").exists(),"run not DONE")
    manifest=json.loads((run/"run_manifest.json").read_text(encoding="utf-8"))
    require(manifest["canonical_data"]["registry_match"] and manifest["canonical_data"]["dataset_id"]==PLAN["dataset"]["id"],"registered dataset")
    require(manifest["canonical_data"]["sha256"].lower()==PLAN["dataset"]["sha256"],"frozen data identity")
    frame=pd.read_csv(ROOT/PLAN["dataset"]["path"])
    config=json.loads((run/"config.json").read_text(encoding="utf-8"))
    entry=config["entrypoint"]
    result=audit_cache(run,frame) if entry.endswith("extract.py") else audit_timing(run) if entry.endswith("timing.py") else audit_benchmark(run,frame)
    result.update(status="PASS",run_id=args.run_id,audit_seconds=time.perf_counter()-started,
                  audit_refits=0)
    destination=ROOT/"reports/rnafm_round9_20261025"/(args.run_id+"_audit.json")
    destination.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
