"""Write the reviewable, non-running tenth-round protocol and configurations."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"configs/experiments/tabicl_round10_20261025"
REPORT=ROOT/"reports/tabicl_round10_20261025/preflight"
ID="tabicl_round10_20261025"
SEEDS={"development_random":list(range(111001,111031)),"development_motif":list(range(113001,113031)),
       "conditional_confirmation_random":list(range(112001,112101))}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name,obj):
    (CONFIG/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def seed_inventory():
    proposed=set(sum(SEEDS.values(),[]))
    collisions=[]
    files=0
    def visit(value,path):
        if isinstance(value,dict):
            for key,item in value.items():
                lower=key.lower().replace("-","_")
                if "seed" in lower and "start" in lower and isinstance(item,int):
                    count=value.get("seed_count",value.get("seeds",value.get("n_seeds",1)))
                    if isinstance(count,int):
                        match=proposed.intersection(range(item,item+count))
                        if match:
                            collisions.append({"file":path,"seeds":sorted(match)})
                if "seed" in lower and isinstance(item,list):
                    match=proposed.intersection(x for x in item if isinstance(x,int))
                    if match:
                        collisions.append({"file":path,"seeds":sorted(match)})
                visit(item,path)
        elif isinstance(value,list):
            if all(isinstance(x,int) for x in value):
                match=proposed.intersection(value)
                if match:
                    collisions.append({"file":path,"seeds":sorted(match)})
            else:
                for item in value:
                    visit(item,path)
    for path in (ROOT/"configs/experiments").rglob("*.json"):
        if CONFIG in path.parents:
            continue
        files+=1
        visit(read(path),str(path.relative_to(ROOT)))
    if collisions:
        raise ValueError(collisions)
    return {"existing_config_files_examined":files,"overlaps":[],"scope":"existing experiment JSON seed starts/counts and explicit integer lists"}


def main():
    assets=read(REPORT/"official_assets.json")
    check=read(REPORT/"forward_check.json")
    category=read(REPORT/"category_handling.json")
    resources=read(REPORT/"resources.json")
    prior=read(ROOT/"reports/rnafm_round9_20261025/stage_decision.json")
    if prior["status"]!="COMPLETE_NO_PROMOTION" or check["status"]!="PASS_SYNTHETIC_TARGET_ONLY" or category["C12_in_development"]:
        raise ValueError("planning_preconditions")
    active=read(ROOT/"data/active_dataset.json")
    registry=pd.read_csv(ROOT/"data/registry.csv").set_index("dataset_id")
    digest=hashlib.sha256((ROOT/active["path"]).read_bytes()).hexdigest()
    if active["dataset_id"]!="fad_latest_20261021" or digest!=str(registry.loc[active["dataset_id"],"sha256"]).lower() or digest!=active["sha256"].lower():
        raise ValueError("active_registered_data_identity")
    frame=pd.read_csv(ROOT/active["path"],usecols=["candidate_id","Sequence"])
    if len(frame)!=2004 or not frame.Sequence.is_unique or not frame.Sequence.str.len().eq(149).all():
        raise ValueError("149nt_sequence_contract")
    inventory=seed_inventory()
    CONFIG.mkdir(parents=True,exist_ok=True)
    model=dict(check["parameters"],model_path=assets["weight_path"],random_state="outer_seed")
    plan={
        "plan_id":ID,"status":"FROZEN_FOR_REVIEW_NO_FORMAL_RUN","formal_development_authorized":False,
        "previous_round":{"id":"rnafm_round9_20261025","status":"COMPLETE_NO_PROMOTION","source":"reports/rnafm_round9_20261025/stage_decision.json"},
        "research_question":"Can one fixed official TabICLv2 regression flow improve independent gbsa ranking over both fixed XGB+P12 and the original equal-rank fusion?",
        "dataset":{"id":active["dataset_id"],"active_pointer":"data/active_dataset.json","registry":"data/registry.csv",
            "path":active["path"],"sha256":digest,"rows":2004,"sequence_length":149,"target":"gbsa","direction":"minimize",
            "positions_1_based":[115,116,117,118,119,133,134,135,136,137,138,139],
            "inputs_allowed":["Sequence"],"candidate_id_role":"alignment only, never a feature","target_processing":"raw API input; official training-only float32 target conversion and affine StandardScaler with inverse transformation"},
        "public_model":{"family":"TabICLv2 regressor","python_class":"tabicl.TabICLRegressor","wrapper_version":check["source_version"],
            "source_repository":assets["source_repository"],"source_commit":assets["source_commit"],"source_path":assets["source_path"],
            "weight_repository":assets["weight_repository"],"weight_revision":assets["weight_revision"],"weight_url":assets["weight_url"],
            "weight_path":assets["weight_path"],"weight_sha256":assets["weight_sha256"],"weight_bytes":assets["weight_bytes"],
            "checkpoints":1,"weight_updates":False,"finetuning":False,"model_parameters":check["model_parameters"],
            "model_kwargs":model,"runtime_bindings":{"random_state":"integer outer_seed, never the literal string","model_path":"resolve the recorded relative path against the project root"},
            "predict_kwargs":{"output_type":"mean"},"precision":"float32, TF32 disabled; no AMP or FA3",
            "runtime_environment":{"PYTHONHASHSEED":"0","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"},
            "ensemble_definition":"8 logical views: four feature permutations each under none and power normalization, generated by pinned official code with outer_seed; arithmetic mean of inverse-scaled point means",
            "batch_size_definition":"ensemble-member batch size 1; primary query batch is the complete outer test set, not one query at a time",
            "context":"complete current outer training set only; no cross-fold fitted preprocessing or label context reuse; kv_cache disabled"},
        "representations":{"P12":{"columns":48,"definition":"design positions ascending, one-hot A/C/G/U at each position; fixed nominal alphabet, float32; no data-fitted category ordering"},
            "C12":{"included":False,"official_behavior":"pandas categorical/string columns -> OrdinalEncoder -> same numerical preprocessing and model tensors",
                "decision":"do not introduce an ordinal base-distance convention; do not add C12 encoded as numbers or a duplicate one-hot arm",
                "evidence":"reports/tabicl_round10_20261025/preflight/category_handling.json"}},
        "arms":[{"id":"T_TABICL_P12","features":"P12","role":"only new candidate","promotable":True},
            {"id":"B_XGB","features":"P12","role":"fixed current squared-error XGB comparator","promotable":False},
            {"id":"B_CAT","features":"PE","role":"frozen fusion member","promotable":False},
            {"id":"B_RF","features":"PKE","role":"frozen fusion member","promotable":False},
            {"id":"B_FUSION","features":"B_XGB/B_CAT/B_RF predictions","role":"original equal normalized-rank fusion","promotable":False}],
        "mainline_controls":{"factory":"scripts/reproduction/refresh_benchmark_20261021.py:make_model",
            "feature_source":"scripts/reproduction/refresh_features_20261021.py:sequence_blocks",
            "member_provenance":"evidence/refresh_20261021/reports/frozen_recipes.json:first_three_recipes",
            "same_split_refit":True,"share_member_fits_with_fusion":True,"training_preprocessing":"training-only variable-column filter and StandardScaler, frozen recipe parameters; no HPO",
            "RF":{"n_estimators":300,"min_samples_leaf":3,"max_features":0.7,"n_jobs":1},
            "XGB":{"n_estimators":500,"max_depth":3,"learning_rate":0.03,"subsample":0.8,"colsample_bytree":0.8,"reg_lambda":5,"n_jobs":1,"tree_method":"hist","device":"cpu"},
            "CatBoost":{"iterations":500,"depth":5,"learning_rate":0.03,"l2_leaf_reg":5,"thread_count":1,"task_type":"CPU"}},
        "splits":{"development_random":{"seed_start":111001,"seed_count":30,"method":"train_test_split(test_size=0.2,random_state=outer_seed)","n_train":1603,"n_test":401},
            "development_motif":{"seed_start":113001,"seed_count":30,"method":"GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=outer_seed)","groups":"Sequence[114:119]","test_rows":"whole groups determine row count"},
            "conditional_confirmation_random":{"seed_start":112001,"seed_count":100,"method":"same 80/20 random protocol"},
            "all_arms_share_splits":True,"save_exact_indices":True,"inner_selection":"none: one checkpoint and one fixed inference configuration; no inner parameter/PCA/feature/fusion selection"},
        "training_only_processing":{"external_preprocessing":"P12 is deterministic per sequence; do not standardize, filter or fit any transform on the full table",
            "official_preprocessing":"fit TransformToNumerical, UniqueFeatureFilter, numerical scalers, power transforms, outlier parameters and affine target scaler solely on current outer training rows; predict calls transform only",
            "model_attention":"pinned model predict_stats uses embed_with_test=False; test data do not adapt training embeddings; save and check single/batch consistency",
            "prediction_input_contract":"X_train,y_train,X_query only; no holdout labels passed; no old141nt sources, dock or target-derived features",
            "context_storage":"bind source dataset plus training indices; do not copy the full dataset into model directories"},
        "evaluation":{"primary_endpoint":"paired random outer-test Spearman gain",
            "primary_comparisons":[["T_TABICL_P12","B_FUSION"],["T_TABICL_P12","B_XGB"]],
            "multiplicity":{"family_size":2,"method":"Bonferroni paired percentile-bootstrap intervals","two_sided_level":0.975,"resamples":20000,"rng_seed":2026102510},
            "spearman":"rankdata+pearsonr on unrounded predictions and original float64 truth; constant prediction=0",
            "top_ties":"round comparison scores to 12 decimals then canonical_index ascending; lower is better; retain original truth for reported values",
            "top10_recall":"lowest ceil(0.1*n_test) prediction/truth sets; intersection divided by ceil(0.1*n_test)",
            "best10_regret":"minimum original gbsa among ten lowest predicted candidates minus test-set minimum",
            "energy_metrics":"MAE/RMSE for TabICL and fixed energy models; none for rank fusion",
            "distance":"nearest current-training P12 Hamming distance: 1,2,>=3; strata with fewer than20 queries remain missing",
            "paired_reporting":"mean, median, adjusted CI, wins/ties/losses with abs(delta)<=1e-12 ties; seeds are dependent splits of one table, not independent datasets",
            "secondary":"motif and distance profiles are diagnostic; no post-hoc choice of view, output statistic, checkpoint or normalization"},
        "development_gate":{"candidate":"T_TABICL_P12","all_arms_complete_and_audited":True,
            "mean_spearman_gain_vs_both_controls_min":0.005,"both_adjusted_ci_lower_gt":0.0,"wins_vs_fusion_fraction_min":0.60,
            "top10_delta_vs_both_controls_min":-0.01,"best10_regret_increase_vs_both_controls_max":0.5,
            "motif_spearman_delta_vs_fusion_min":-0.01,"motif_top10_delta_vs_fusion_min":-0.02,"motif_regret_increase_vs_fusion_max":1.0,
            "median_per_seed_complete_cost_ratio_vs_fusion_max":4.0,"median_warm_context_new401_seconds_max":10.0},
        "confirmation":{"maximum_workflows":1,"formal_authorization_in_this_task":False,
            "entry":"all development gates pass AND candidate random development mean Spearman>=0.60, following the project staged 0.60 research plan",
            "entry_mean_spearman_min":0.60,"below_entry":"credible gain below0.60 is retained as surrogate evidence; stop this batch without automatic 100-seed confirmation",
            "repeat":"same one checkpoint, 8 views, all current-training preprocessing, output mean and same-split refitted controls; no selection by outer-test results",
            "comparisons_and_multiplicity":"same two comparisons and 97.5% adjusted paired intervals",
            "acceptance":"all random gain/CI/win/top/regret/cost gates unchanged; 100-seed candidate mean>=0.60; full audits; retain development motif guards",
            "mean_interval":"report marginal 95% percentile bootstrap CI for the arithmetic mean; threshold concerns mean>=0.60, not CI wholly>=0.60"},
        "algorithm_stage":{"authorized":False,"necessary_conditions":["100 new random seeds: arithmetic mean test Spearman>=0.60","positive paired evidence vs fusion and all frozen auxiliary/resource gates","independent prediction and training-only-processing audits PASS"],
            "below_threshold":"remain surrogate_model","at_threshold":"record qualification only; any algorithm experiment still requires separate user authorization"},
        "cost":{"one_time":"public asset download/transfer/validation, imports and first CUDA setup separately; no online checkpoint fallback during runs",
            "fit":"P12 construction, checkpoint read and GPU transfer, training-context feature/target transforms; fit is ICL context preparation, not gradient training",
            "prediction":"all eight views, train-context recomputation with kv_cache=False, query transforms/transfers, model forward, inverse target scaling and mean aggregation; no exclusion of slow views",
            "gate":"per random seed: candidate feature+entire fit+first full test predict wall seconds divided by same-split complete fixed-fusion feature/preprocessing/three-member-fit/predict/rank wall seconds; median of30 paired ratios",
            "warm":"after each random seed main prediction, one uncached query and one complete401-query call under the same fitted context; no KV or query prediction reuse; report median/p95",
            "cold":"report process/import, asset validation, context fit and first prediction separately from warm repeated-query cost; weight load remains included in each official fit",
            "resources":"CUDA-event elapsed and wall time, peak allocated/reserved VRAM, peak process RSS, checkpoint I/O and physical shared-control totals",
            "measurements_do_not_select_models":True},
        "budget":{"new_candidates":1,"public_regression_checkpoints":1,"parameter_search_configs":1,"inner_search_fits":0,
            "views_per_predict":8,"ensemble_batch_size":1,"development_outer_splits":60,"development_output_cells":300,
            "development_candidate_context_fits":60,"development_fixed_member_fits":180,"development_timing_extra_predict_calls":60,
            "development_audit_replay_context_fits":6,"development_predict_calls_total_max":126,"development_logical_view_forwards_max":1008,
            "confirmation_outer_splits_max":100,"confirmation_output_cells_max":500,"confirmation_fixed_member_fits_max":300,
            "confirmation_candidate_context_fits":100,"confirmation_timing_extra_predict_calls":200,"confirmation_audit_replay_context_fits":5,
            "confirmation_predict_calls_total_max":305,"confirmation_logical_view_forwards_max":2440,
            "development_wall_hours_max":4,"confirmation_wall_hours_max":4,"development_gpu_elapsed_seconds_max":1800,"confirmation_gpu_elapsed_seconds_max":3600,
            "development_cpu_core_hours_max":6,"confirmation_cpu_core_hours_max":10,"workers_total_max":7,"gpu_processes":1,"cpu_baseline_workers_max":6,"threads_per_worker":1,
            "peak_vram_gib_per_gpu_process_max":24,"peak_rss_gib_per_process_max":16,"new_artifacts_gib_max":10,
            "resource_failure":"retain failed/pending cells and stop; no smaller ensemble, new precision, context subsampling, alternative checkpoint or extra search"},
        "implementation_and_audit":{"future_runner":"scripts/run_experiment.py","future_source_namespace":"scripts/reproduction/tabicl_round10_20261025/",
            "future_run_prefix":ID+"_","future_evidence_directory":"evidence/tabicl_round10_20261025/","report_directory":"reports/tabicl_round10_20261025/",
            "launch":"only after subsequent formal authorization, targeted checks and fresh load check; Linux nohup, per-arm/per-seed checkpoints",
            "checks":["P12 coordinates/column order/alphabet and no ordinal base input","public regression weight/API/kwargs and eight-view budget","training-only fitted feature/target states and test-label perturbation invariance","single/batch and repeat point-prediction consistency","saved candidate IDs and exact shared random/motif splits","read-only capture of eight already-computed view outputs and mean/inverse-scale reconstruction","original-truth metrics and exact member-rank fusion","paired bootstrap correction, ratio-before-median costs and full physical resource ledger"],
            "independent_replay_development_seeds":[111001,111015,111030,113001,113015,113030],
            "independent_replay_confirmation_seeds":[112001,112025,112050,112075,112100],
            "replay_tolerance":{"absolute":1e-4,"relative":1e-5,"metric_source":"saved original unrounded predictions; replay does not replace them"},
            "all_prediction_metric_audit":True,"failures":"retain FAILED configuration/cell; incomplete flow cannot be promoted or scored on a reduced subset"},
        "scope":{"current_task":"reviewable protocol, machine configs and synthetic-target feasibility only",
            "formal_development_started":False,"real_gbsa_preflight_scoring":False,"scheduled_monitoring":False,
            "excluded":["C12 ordinal input","HPO/AutoML","checkpoint or precision selection by gbsa scores","finetuning","new fusion or weights","dock/target-derived features","old141nt assets","real GBSA/MD/wet lab","algorithm experiments"],
            "evidence_boundary":"same-table repeated splits, not independent external validation; no assumption that0.60 is reachable"}}
    b=plan["budget"]
    if (b["development_outer_splits"]+b["development_timing_extra_predict_calls"]+b["development_audit_replay_context_fits"])*8!=b["development_logical_view_forwards_max"]:
        raise ValueError("development_inference_budget_arithmetic")
    if (100+b["confirmation_timing_extra_predict_calls"]+b["confirmation_audit_replay_context_fits"])*8!=b["confirmation_logical_view_forwards_max"]:
        raise ValueError("confirmation_inference_budget_arithmetic")
    if plan["evaluation"]["multiplicity"]["two_sided_level"]!=1-.05/len(plan["evaluation"]["primary_comparisons"]):
        raise ValueError("primary_multiplicity_contract")
    write("frozen_plan.json",plan)
    write("model_config.json",{"status":"FROZEN_NONEXECUTABLE_MODEL_SPEC","class":"tabicl.TabICLRegressor","kwargs":model,
        "runtime_bindings":plan["public_model"]["runtime_bindings"],"predict_kwargs":{"output_type":"mean"}})
    write("source_lock.json",plan["public_model"])
    write("environment_lock.json",{"python":resources["python"],"executable":resources["executable"],"packages":resources["packages"],
        "torch_cuda":resources["torch_cuda"],"tabicl_source_version":check["source_version"],"source_import":"pinned external source src directory, not an environment upgrade",
        "base_environment_modified":False,"precision":plan["public_model"]["precision"],"runtime_environment":plan["public_model"]["runtime_environment"]})
    write("seed_manifest.json",{"plan_id":ID,"seeds":SEEDS,"inventory":inventory})
    for phase in SEEDS:
        write(phase+".json",{"status":"RESERVED_NOT_AUTHORIZED","runnable":False,"plan":"configs/experiments/"+ID+"/frozen_plan.json",
            "dataset_id":active["dataset_id"],"phase":phase,"split":plan["splits"][phase],"arms":[a["id"] for a in plan["arms"]],
            "expected_output_rows":len(SEEDS[phase])*5,"future_run_id":ID+"_"+phase,"future_runner":"scripts/run_experiment.py"})
    with (CONFIG/"recipes.csv").open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=["id","features","role","promotable"])
        writer.writeheader();writer.writerows(plan["arms"])
    acceptance={"status":"PASS_PLANNING_AND_SYNTHETIC_FEASIBILITY","dataset_id":active["dataset_id"],"registry_match":True,
        "rows":2004,"sequence_length":149,"seeds_overlap":False,"source_and_weight_pinned":True,"C12_included":False,
        "real_gbsa_labels_used_in_preflight":False,"real_gbsa_metrics_computed":False,"formal_development_authorized":False,"formal_development_started":False,
        "base_environment_modified":False,"scheme":"one TabICL P12 candidate, two corrected primary comparisons; no tuning",
        "preflight_forward":"forward_check.json","resource_snapshot":"resources.json","official_assets":"official_assets.json"}
    (REPORT/"planning_acceptance.json").write_text(json.dumps(acceptance,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":plan["status"],"seed_inventory":inventory,"preflight":check["status"],"development_started":False}))


if __name__=="__main__":
    main()
