"""Independent CPU audit of every prediction and the six official replays."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import time
import resource

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr,rankdata
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


def read(path):return json.loads(path.read_text(encoding="utf-8"))


def require(condition,name):
    if not condition:raise AssertionError(name)


def metric(y,p,ix,energy):
    a=np.lexsort((ix,np.round(y,12)));b=np.lexsort((ix,np.round(p,12)));k=int(np.ceil(.1*len(ix)))
    result={"spearman":0.0 if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
        "top10_recall":len(set(a[:k])&set(b[:k]))/k,"best10_regret":float(min(y[b[:10]])-min(y))}
    if energy:result.update(mae=float(np.mean(abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))))
    return result


def main():
    started=time.perf_counter();cpu=time.process_time()
    from scripts.reproduction.tabicl_fusion_round11_20261025.common import Budget,save_json
    report=ROOT/"reports/tabicl_fusion_round11_20261025/execution";frozen=read(ROOT/"configs/experiments/tabicl_fusion_round11_20261025/frozen_plan.json")
    sys.path.insert(0,str(ROOT/frozen["members"]["T_TABICL"]["public_model"]["source_path"]/"src"))
    from tabicl._sklearn.preprocessing import PreprocessingPipeline,TransformToNumerical,UniqueFeatureFilter,EnsembleGenerator
    from scripts.reproduction.refresh_features_20261021 import sequence_blocks
    frame=pd.read_csv(ROOT/frozen["dataset"]["path"]);y=frame.gbsa.to_numpy(float)
    sites=frozen["dataset"]["positions_1_based"]
    codes=np.array([["ACGU".index(s[j-1]) for j in sites] for s in frame.Sequence],dtype=np.int8)
    compact=np.eye(4,dtype=np.float32)[codes].reshape(len(frame),48)
    blocks,_=sequence_blocks(frame.Sequence)
    matrices={"B_XGB":compact,"B_CAT":np.concatenate([blocks[b] for b in "PE"],1),"B_RF":np.concatenate([blocks[b] for b in "PKE"],1)}
    families={"B_XGB":"XGB","B_CAT":"CatBoost","B_RF":"RF"}
    arms=["T_TABICL","B_XGB","B_CAT","B_RF","B_FUSION","F_TX","F_T3"]
    fused={"B_FUSION":arms[1:4],"F_TX":arms[:2],"F_T3":arms[:4]}
    checked=0;queryrows=0;preprocessors=0;reproduced=0;max_model_error=0.0;distance_rows=[]
    audit_rows=[]
    for phase in ("random","motif"):
        run=ROOT/f"runs/tabicl_fusion_round11_20261025_development_{phase}";out=run/"checkpoints"
        require((run/"DONE").exists() and not (run/"FAILED").exists(),"completed_run_"+phase)
        require(not list(out.glob("*FAILED*")),"no_failed_cells")
        manifest=read(run/"run_manifest.json")
        require(manifest["canonical_data"]["registry_match"] and manifest["canonical_data"]["sha256"].lower()==frozen["dataset"]["sha256"],"active_dataset_identity")
        config=read(run/"config.json");spec=frozen["splits"]["development_"+phase]
        used=["scripts/run_experiment.py","scripts/reproduction/refresh_features_20261021.py",
            "scripts/reproduction/refresh_benchmark_20261021.py","scripts/reproduction/rnafm_round9_20261025/common.py"]
        used += ["scripts/reproduction/tabicl_fusion_round11_20261025/"+name for name in ("benchmark.py","common.py","__init__.py")]
        used += ["scripts/reproduction/tabicl_round10_20261025/"+name for name in ("benchmark.py","common.py","model.py")]
        for relative in used:
            expected=manifest["source_manifest"]["files"][relative]
            require(hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected,"preserved_runtime_source_"+relative)
        require(config["arguments"]["seed-start"]==spec["seed_start"] and config["arguments"]["seeds"]==30,"frozen_seed_config")
        full=pd.read_csv(run/"metrics.csv",float_precision="round_trip")
        require(len(full)==210 and full.status.eq("PASS").all(),"all_210_cells")
        for seed in range(spec["seed_start"],spec["seed_start"]+30):
            if phase=="random":train,test=train_test_split(np.arange(len(frame)),test_size=.2,random_state=seed)
            else:
                groups=np.array([s[114:119] for s in frame.Sequence])
                train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(np.arange(len(frame)),groups=groups))
                require(set(groups[train]).isdisjoint(groups[test]),"whole_fragment_groups")
            split=read(out/f"split_{seed}.json")
            require(np.array_equal(train,split["train"]) and np.array_equal(test,split["test"]),"exact_shared_split")
            distances=np.rint(cdist(codes[test],codes[train],"hamming").min(1)*12).astype(int)
            require(np.all(distances>=1),"no_sequence_overlap")
            records={arm:read(out/f"cells/{phase}_{seed}_{arm}.json") for arm in arms}
            predictions={}
            for arm in arms:
                row=records[arm]
                data=pd.read_csv(out/"cells"/row["prediction_file"],float_precision="round_trip")
                require(len(data)==len(test) and np.array_equal(data.canonical_index,test),"prediction_alignment")
                require(data.candidate_id.tolist()==frame.candidate_id.iloc[test].tolist(),"candidate_ids")
                require(np.array_equal(data.truth,y[test]) and np.array_equal(data.min_train_hamming,distances),"original_truth_distance")
                predictions[arm]=data.prediction.to_numpy()
                require(np.isfinite(predictions[arm]).all(),"finite_predictions")
            for derived,names in fused.items():
                rebuilt=np.mean([rankdata(predictions[name])/len(test) for name in names],axis=0)
                require(np.max(abs(rebuilt-predictions[derived]))<1e-12,"member_rank_fusion_"+derived)
                predictions[derived]=rebuilt
            for arm in arms:
                row=records[arm];independent=metric(y[test],predictions[arm],test,arm not in fused)
                indexed=full[(full.seed==seed)&(full.recipe_id==arm)]
                require(len(indexed)==1,"unique_seed_arm")
                for key,value in independent.items():
                    require(abs(row[key]-value)<1e-9 and abs(float(indexed.iloc[0][key])-value)<1e-9,"recomputed_"+key)
                if arm in fused:require("mae" not in row and "rmse" not in row,"fusion_has_no_energy_units")
                audit_rows.append({"phase":phase,"seed":seed,"recipe_id":arm,**independent})
                checked+=1;queryrows+=len(test)
                for label,mask in (("1",distances==1),("2",distances==2),(">=3",distances>=3)):
                    n=int(mask.sum());part={"phase":phase,"seed":seed,"recipe_id":arm,"distance":label,"n_test":n,
                        "status":"EVALUATED" if n>=20 else "INSUFFICIENT_ROWS"}
                    if n>=20:part.update(metric(y[test][mask],predictions[arm][mask],test[mask],arm not in fused))
                    distance_rows.append(part)
            cost=read(out/f"cost_inputs_{seed}.json");tree_cost=read(out/f"tree_costs_{seed}.json")
            require(cost["cold_features"]["P12"]==records["T_TABICL"]["p12_feature_seconds"],"one_shared_P12_charge")
            for member in arms[:4]:
                expected=records[member]["fit_seconds"]+records[member]["prediction_seconds"]+records[member].get("preprocessing_seconds",0)
                require(abs(expected-cost["cold_member_seconds"][member])<1e-9,"full_member_cold_cost")
            require(cost["cold_features"]["sequence"]==tree_cost["features"]["sequence"],"full_tree_feature_generation_cost")
            for arm in arms:
                names=fused.get(arm,[arm]);feature=cost["cold_features"]["P12"] if any(n in names for n in ("T_TABICL","B_XGB")) else 0
                if any(n in names for n in ("B_CAT","B_RF")):feature+=cost["cold_features"]["sequence"]
                feature+=sum(cost["cold_features"].get("assembly_"+name,0) for name in names)
                member_seconds=sum(cost["cold_member_seconds"][name] for name in names)
                row=records[arm]
                require(abs(row["feature_seconds"]-feature)<1e-9 and abs(row["member_seconds"]-member_seconds)<1e-9,"full_logical_cost_no_shared_discount")
                require(abs(row["total_seconds"]-feature-member_seconds-row["rank_seconds"])<1e-9,"complete_cost_sum")
                indexed=full[(full.seed==seed)&(full.recipe_id==arm)].iloc[0]
                require(abs(indexed.total_seconds-row["total_seconds"])<1e-9,"cost_table_alignment")
            if phase=="random":
                warm_predictions={"T_TABICL":np.load(out/f"tabicl_warm_{seed}.npy")}
                with np.load(out/f"tree_warm_{seed}.npz") as warm:
                    warm_predictions.update({name:warm[name] for name in arms[1:4]})
                for name in arms[:4]:require(np.allclose(warm_predictions[name],predictions[name],atol=1e-4 if name=="T_TABICL" else 1e-9,rtol=1e-5 if name=="T_TABICL" else 0),"fresh_query_warm_prediction")
                require(cost["warm_features"]["P12"]==records["T_TABICL"]["warm_p12_seconds"] and cost["warm_features"]["sequence"]==tree_cost["warm_features"]["sequence"],"raw_sequence_warm_feature_cost")
                for arm in arms:
                    names=fused.get(arm,[arm]);feature=cost["warm_features"]["P12"] if any(n in names for n in ("T_TABICL","B_XGB")) else 0
                    if any(n in names for n in ("B_CAT","B_RF")):feature+=cost["warm_features"]["sequence"]
                    feature+=sum(cost["warm_features"].get("assembly_"+name,0) for name in names)
                    seconds=sum(cost["warm_member_seconds"][name] for name in names)
                    row=records[arm]
                    require(abs(row["warm_full401_seconds"]-feature-seconds-row["warm_rank_seconds"])<1e-9,"complete_warm_all_member_cost")
                    if arm in fused:
                        expected=np.mean([rankdata(warm_predictions[name])/len(test) for name in names],axis=0)
                        require(np.max(abs(expected-np.load(out/f"warm_{seed}_{arm}.npy")))<1e-12,"full_query_warm_fusion")
            states=joblib.load(out/f"models/candidate_{seed}.joblib")
            require(np.array_equal(states["train"],train) and np.array_equal(states["test"],test),"candidate_context_binding")
            expected_kwargs={**frozen["members"]["T_TABICL"]["public_model"]["model_kwargs"],"random_state":seed}
            require(states["kwargs"]==expected_kwargs and states["source_checkpoint"]==frozen["members"]["T_TABICL"]["public_model"]["weight_path"],"fixed_checkpoint_and_inference_config")
            require(states["model_config"].get("max_classes")==0,"official_regression_architecture")
            expected_target=StandardScaler().fit(y[train].astype(np.float32).reshape(-1,1))
            for key in ("mean_","scale_","var_"):
                require(np.allclose(getattr(states["y_scaler"],key),getattr(expected_target,key),atol=1e-10,rtol=1e-10),"training_only_target_"+key)
            encoder=TransformToNumerical().fit(compact[train]);encoded=encoder.transform(compact[train])
            require(np.allclose(states["X_encoder"].tfm_.statistics_,encoder.tfm_.statistics_),"training_imputer")
            unique=UniqueFeatureFilter().fit(encoded);active=unique.features_to_keep_
            require(np.array_equal(active,states["unique_filter"].features_to_keep_),"training_unique_columns")
            generator=EnsembleGenerator(n_estimators=8,norm_methods=["none","power"],feat_shuffle_method="latin",
                outlier_threshold=4.0,random_state=seed,classification=False).fit(encoded,expected_target.transform(y[train].astype(np.float32).reshape(-1,1)).ravel())
            expected_views=[{"normalization":method,"feature_permutation":list(pattern)} for method,patterns in generator.feature_shuffles_.items() for pattern in patterns]
            require(expected_views==states["views"] and len(expected_views)==8,"eight_frozen_generated_views")
            for method,saved in states["preprocessors"].items():
                fresh=PreprocessingPipeline(normalization_method=method,outlier_threshold=4.0,random_state=seed).fit(encoded[:,active])
                for key in ("mean_","scale_"):
                    require(np.allclose(getattr(fresh.standard_scaler_,key),getattr(saved.standard_scaler_,key),atol=1e-10,rtol=1e-10),"training_feature_scaler")
                if method=="power":
                    require(np.allclose(fresh.normalizer_.lambdas_,saved.normalizer_.lambdas_,atol=1e-9),"training_power_lambda")
                    for key in ("mean_","scale_"):
                        require(np.allclose(getattr(fresh.normalizer_._scaler,key),getattr(saved.normalizer_._scaler,key)),"training_power_scaler")
                for key in ("means_","stds_","lower_bounds_","upper_bounds_"):
                    require(np.allclose(getattr(fresh.outlier_remover_,key),getattr(saved.outlier_remover_,key)),"training_outlier_state")
                require(np.allclose(fresh.transform(encoder.transform(compact[test])[:,active]),saved.transform(encoder.transform(compact[test])[:,active])),"query_transform_from_training_state")
                preprocessors+=1
            with np.load(out/f"views_{seed}.npz") as view:
                scaled,raw=view["scaled"],view["raw"]
                require(scaled.shape==(8,len(test)) and raw.shape==scaled.shape,"all_saved_view_outputs")
                inverse=states["y_scaler"].inverse_transform(scaled.reshape(-1,1)).reshape(8,len(test))
                require(np.array_equal(inverse,raw),"per_view_inverse_target")
                require(np.allclose(raw.mean(0),predictions["T_TABICL"],atol=1e-6,rtol=1e-6),"official_mean_of_eight")
            bundle=joblib.load(out/f"models/controls_{seed}.joblib")
            require(np.array_equal(bundle["train"],train) and np.array_equal(bundle["test"],test),"baseline_training_binding")
            for arm,member in bundle["members"].items():
                matrix=matrices[arm];active=np.flatnonzero(np.ptp(matrix[train],axis=0)>1e-10)
                require(np.array_equal(active,member["active"]),"baseline_training_variable_filter")
                scaler=StandardScaler().fit(matrix[train][:,active])
                require(np.allclose(scaler.mean_,member["scaler"].mean_) and np.allclose(scaler.scale_,member["scaler"].scale_),"baseline_training_scaler")
                params=member["model"].get_params();expected=frozen["tree_preprocessing"][families[arm]]
                require(all(params[key]==value for key,value in expected.items()),"frozen_baseline_parameters")
                seed_key="random_seed" if arm=="B_CAT" else "random_state"
                require(params[seed_key]==seed,"baseline_outer_seed")
                again=member["model"].predict(member["scaler"].transform(matrix[test][:,active]))
                error=float(np.max(abs(again-predictions[arm])));max_model_error=max(max_model_error,error)
                require(error<1e-9,"saved_baseline_prediction_replay");reproduced+=1
    replay_run=ROOT/"runs/tabicl_fusion_round11_20261025_audit_replay"
    require((replay_run/"DONE").exists(),"six_complete_independent_replays")
    replay=pd.read_csv(replay_run/"metrics.csv")
    require(replay.seed.tolist()==frozen["implementation_and_audit"]["independent_gpu_development_replay_seeds"] and replay.status.eq("PASS").all(),"frozen_replay_seeds")
    for row in replay.itertuples():
        original=pd.read_csv(ROOT/f"runs/tabicl_fusion_round11_20261025_development_{row.phase}/checkpoints/cells/{row.phase}_{row.seed}_T_TABICL.csv",float_precision="round_trip")
        repeated=pd.read_csv(replay_run/f"checkpoints/replay_{row.seed}.csv",float_precision="round_trip")
        require(np.array_equal(original.canonical_index,repeated.canonical_index) and np.allclose(original.prediction,repeated.prediction,atol=1e-4,rtol=1e-5),"independent_six_replay_files")
    ledgers=[read(path) for run in (ROOT/"runs").glob("tabicl_fusion_round11_20261025_*") if run.is_dir() for path in (run/"checkpoints").glob("*_resource*.json")]
    require(sum(r.get("tree_fits",0) for r in ledgers)==180,"180_frozen_control_fits")
    require(sum(r.get("tree_predict_calls",0) for r in ledgers)==270,"main_and_warm_tree_calls_before_audit_ledger")
    require(sum(r.get("context_fits",0) for r in ledgers)==66,"context_fit_budget")
    require(sum(r.get("predict_calls",0) for r in ledgers)==96,"predict_call_budget")
    require(sum(r.get("logical_views",0) for r in ledgers)==768,"logical_view_budget")
    require(all(r.get("peak_rss_gib",0)<=16 and r.get("peak_allocated_gib",0)<=24 and r.get("peak_reserved_gib",0)<=24 for r in ledgers),"memory_budget")
    pd.DataFrame(audit_rows).to_csv(report/"independently_recomputed_metrics.csv",index=False,float_format="%.17g")
    pd.DataFrame(distance_rows).to_csv(report/"distance_strata.csv",index=False,float_format="%.17g")
    summary={"status":"PASS",
        "prediction_cells":checked,"prediction_rows":queryrows,"training_preprocessors":preprocessors,
        "saved_baseline_model_prediction_replays":reproduced,"max_baseline_prediction_difference":max_model_error,
        "independent_gpu_context_replays":6,"all_source_csvs_preserved":True,
        "failed_cells_omitted":False,"seconds":time.perf_counter()-started}
    save_json(replay_run/"checkpoints/independent_audit_resource.json",{"cpu_seconds":time.process_time()-cpu,"physical_wall_seconds":time.perf_counter()-started,
        "peak_rss_gib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,"tree_predict_calls":180})
    summary["resource_totals"]=Budget().check()
    summary["wall_seconds_to_audit"]=time.time()-read(report/"stage_clock.json")["development_started_unix"]
    save_json(report/"independent_audit.json",summary)
    print(json.dumps(summary))


if __name__=="__main__":main()
