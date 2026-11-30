"""Write the review-only fixed TabPFN regression protocol."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ID="tabpfn_round12_20261025"
CONFIG=ROOT/"configs/experiments"/ID
REPORT=ROOT/"reports"/ID
SEEDS={"development_random":list(range(131001,131031)),
       "development_motif":list(range(133001,133031)),
       "conditional_confirmation_random":list(range(132001,132101))}


def read(path):return json.loads(path.read_text(encoding="utf-8"))


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def seed_inventory():
    proposed=set(sum(SEEDS.values(),[]));overlaps=[];count=0
    def visit(value,path):
        if isinstance(value,dict):
            normal={k.lower().replace("-","_"):v for k,v in value.items()}
            for key,item in normal.items():
                if "seed" in key and "start" in key and isinstance(item,int):
                    n=normal.get("seed_count",normal.get("seeds",normal.get("n_seeds",1)))
                    if isinstance(n,int):
                        match=proposed.intersection(range(item,item+n))
                        if match:overlaps.append({"file":path,"seeds":sorted(match)})
                if "seed" in key and isinstance(item,int) and item in proposed:
                    overlaps.append({"file":path,"seeds":[item]})
                visit(item,path)
        elif isinstance(value,list):
            if value and all(isinstance(x,int) for x in value):
                match=proposed.intersection(value)
                if match:overlaps.append({"file":path,"seeds":sorted(match)})
            else:
                for item in value:visit(item,path)
    paths=list((ROOT/"configs/experiments").rglob("*.json"))
    paths+=list((ROOT/"runs").rglob("config.json"))+list((ROOT/"evidence").rglob("config.json"))
    for path in sorted(set(paths)):
        if CONFIG in path.parents:continue
        count+=1;visit(read(path),path.relative_to(ROOT).as_posix())
    if overlaps:raise ValueError({"occupied_seeds":overlaps})
    return {"existing_config_files_examined":count,"overlaps":overlaps,
            "scope":"experiment JSON explicit integer seeds and seed_start/count; local and recovered run configs"}


def main():
    if CONFIG.exists():raise FileExistsError("Round12 frozen originals already exist")
    old=read(ROOT/"configs/experiments/tabicl_fusion_round11_20261025/frozen_plan.json")
    previous=read(ROOT/"reports/tabicl_fusion_round11_20261025/execution/stage_decision.json")
    audit=read(ROOT/"reports/tabicl_fusion_round11_20261025/execution/independent_audit.json")
    if previous["status"]!="COMPLETE_NO_PROMOTION" or audit["status"]!="PASS":
        raise ValueError("Audited round11 completion required")
    assets=read(REPORT/"preflight/official_assets.json")
    resources=read(REPORT/"preflight/resources.json")
    feasible=read(REPORT/"preflight_train_only_cache/forward_check.json")
    protocol=read(REPORT/"preflight_train_only_cache/synthetic_protocol.json")
    if feasible["status"]!="PASS_SYNTHETIC_TARGET_ONLY" or protocol["parameters"]["fit_mode"]!="fit_with_cache":
        raise ValueError("Training-only cache path must pass synthetic feasibility")
    if feasible["real_gbsa_labels_used"] or feasible["real_gbsa_metrics_computed"]:raise ValueError("Synthetic-only boundary")
    if feasible["arms"][0]["fitted_categorical_indices"]!=[] or feasible["arms"][1]["fitted_categorical_indices"]!=list(range(12)):
        raise ValueError("Declared nominal feature contract")
    if feasible["arms"][0]["inference_config_resolved"]!=feasible["arms"][1]["inference_config_resolved"]:
        raise ValueError("Same fixed inference presets required")
    active=read(ROOT/"data/active_dataset.json")
    with (ROOT/"data/registry.csv").open(encoding="utf-8-sig",newline="") as stream:
        registered=next(row for row in csv.DictReader(stream) if row["dataset_id"]==active["dataset_id"])
    if active["dataset_id"]!=old["dataset"]["id"] or active["path"]!=old["dataset"]["path"] or active["sha256"].lower()!=registered["sha256"].lower() or active["sha256"].lower()!=old["dataset"]["sha256"]:
        raise ValueError("Registered active data identity differs")
    frame=pd.read_csv(ROOT/active["path"],usecols=["candidate_id","Sequence"])
    if len(frame)!=2004 or not frame.Sequence.is_unique or not frame.Sequence.str.len().eq(149).all():
        raise ValueError("Current 2004 unique149nt sequence contract")
    inventory=seed_inventory()
    public={**assets,"family":"TabPFN-v2 regressor","wrapper_version":"8.2.0",
        "source_license":"Prior Labs License1.2, Dec2025; retain LICENSE/NOTICE and attribution",
        "source_license_path":assets["source_path"]+"/LICENSE",
        "weight_license_url":"https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/a49ec0747ef5c0c5f779e96687893e526448fa6a/LICENSE.txt",
        "version_choice":"existing compatible8.2.0 official source and one public v2 checkpoint; bounded version-specific study, not a comparison of TabPFN releases",
        "python_class":"tabpfn.TabPFNRegressor","checkpoints":1,"weight_updates":False,
        "finetuning":False,"constructor_kwargs":deepcopy(protocol["parameters"]),
        "inference_overrides":deepcopy(protocol["inference_overrides"]),
        "resolved_inference_config":deepcopy(feasible["arms"][0]["inference_config_resolved"]),
        "precision":"torch.float32; TF32 disabled; no AMP, KV quantization or torch.compile",
        "runtime_bindings":{"model_path":"absolute project-root-resolved pinned weight path",
            "random_state":"integer outer_seed","inference_precision":"torch.float32",
            "categorical_features_indices":"[] forP12; list(range(12)) forC12"},
        "predict_kwargs":{"output_type":"mean"},
        "ensemble":"exactly8 correlated official preprocessing/permutation views; average_before_softmax=False, temperature0.9; average per-view predictive distributions then return raw-scale distribution mean",
        "context":"all current outer-training rows only; fresh preprocessing and FP32 KV/feature-statistics cache for each seed and representation; no cross-fold reuse",
        "automatic_download_or_model_substitution":False,
        "source_import":"pinned official external src directory prepended in isolated model process; no package install or base-environment edit"}
    members=deepcopy(old["members"])
    candidates=[{"id":"T_PFN_P12","kind":"energy_candidate","features":"P12","promotable":True},
                {"id":"T_PFN_C12","kind":"energy_candidate","features":"C12","promotable":True}]
    arms=candidates+[{"id":name,"kind":"energy_reference","promotable":False} for name in members]
    arms.append({"id":"B_FUSION","kind":"rank_reference","members":["B_XGB","B_CAT","B_RF"],
                 "weights":[1/3]*3,"promotable":False})
    evaluation=deepcopy(old["evaluation"])
    evaluation["primary_comparisons"]=[[a["id"],"T_TABICL"] for a in candidates]
    evaluation["multiplicity"]["rng_seed"]=2026102512
    evaluation["energy_errors"]="MAE/RMSE for both TabPFN outputs, TabICL and individual trees; no energy error for original rank fusion"
    evaluation["distance"]="minimum12-site Hamming distance to current training sequences:0,1,2,>=3;0 is a diagnostic bucket expected empty for unique active sequences; fewer than20 queries=>missing with n shown"
    evaluation["secondary"]="candidate vs fixed XGB/original fusion; motif, distance and marginal means use descriptive95% intervals, no added promotion endpoint or feature choice"
    gate={"all60_splits_and420_outputs_complete_and_independently_audited":True,
          "random_mean_paired_spearman_gain_vs_TabICL_min":0.005,
          "random_adjusted_97_5_ci_lower_gt":0.0,"random_win_fraction_vs_TabICL_min":0.60,
          "random_mean_top10_recall_delta_vs_TabICL_min":-0.01,
          "random_mean_best10_regret_increase_vs_TabICL_max":0.5,
          "motif_mean_spearman_delta_vs_TabICL_min":-0.01,
          "motif_mean_top10_recall_delta_vs_TabICL_min":-0.02,
          "motif_mean_best10_regret_increase_vs_TabICL_max":1.0,
          "median_random_seedwise_complete_cost_ratio_vs_TabICL_max":5.0,
          "median_random_seedwise_complete_cost_ratio_vs_original_fusion_max":1.25,
          "median_random_end_to_end_warm401_seconds_max":10.0,
          "qualification_additional_random_mean_spearman_min":0.60}
    budget={"development_outer_splits":60,"development_outputs":420,"development_main_member_builds":360,
        "development_tabpfn_context_fits":120,"development_tabicl_context_fits":60,"development_tree_fits":180,
        "development_tabpfn_main_predict_calls":120,"development_tabpfn_warm_predict_calls":60,
        "development_tabpfn_audit_context_fits":12,"development_tabpfn_predict_calls_max":192,
        "development_tabpfn_logical_predict_views_max":1536,"development_tabpfn_context_view_builds_max":1056,
        "development_tabicl_audit_context_fits":6,"development_tabicl_predict_calls_max":96,
        "development_tabicl_logical_predict_views_max":768,"development_tree_predict_calls_max":450,
        "development_tree_saved_model_audit_calls":180,"views_per_foundation_model":8,
        "development_wall_hours_max":4,"development_cpu_core_hours_max":8,
        "development_gpu_cuda_event_seconds_max":3600,"workers_total_max":7,
        "gpu_model_processes_max":1,"cpu_tree_workers_max":6,"threads_per_worker":1,
        "peak_allocated_or_reserved_gpu_gib_max":24,"peak_process_rss_gib_max":16,
        "new_artifacts_gib_max":10,"per_main_seed_member_unit_seconds_max":600,
        "conditional_confirmation_authorized":False,"conditional_confirmation_selected_candidates_max":1,
        "conditional_confirmation_outputs_max":600,"conditional_confirmation_tabpfn_context_fits":100,
        "conditional_confirmation_tabicl_context_fits":100,"conditional_confirmation_tree_fits":300,
        "conditional_confirmation_gpu_audit_context_fits_per_foundation_model":5,
        "conditional_confirmation_predict_calls_per_foundation_model_max":205,
        "conditional_confirmation_predict_views_per_foundation_model_max":1640,
        "conditional_confirmation_tree_predict_calls_max":900,
        "conditional_confirmation_wall_hours_max":4,"conditional_confirmation_cpu_core_hours_max":12,
        "conditional_confirmation_gpu_cuda_event_seconds_max":7200,
        "preflight_total_context_fits":4,"preflight_total_predict_calls":16,
        "preflight_total_logical_predict_views":128,"preflight_real_label_scores":0,
        "search_configs":0,"hpo_fits":0,"finetuning_updates":0,
        "execution_order":"random then motif then six fixed independent replays; one GPU model process at a time, no overlap between foundation-model fits",
        "overload":"defer before launch when project workers>=7, GPU0free<24GiB, RAMfree<32GiB, diskfree<15GiB or1min load>72; no background monitor"}
    cost={"complete_per_flow":"raw sequence feature construction/assembly + constructor/checkpoint read/device transfer + current-training preprocessing/context KV construction or tree fit + first complete outer-test prediction + inverse mapping; fusion additionally includes every tree and exact rank aggregation",
        "ratios":"compute C_candidate(seed)/C_reference(seed) for every same random split then take median30; never divide separate medians or charge only the fastest member",
        "reference_ratios":["TabICL(primary cost ceiling5)","original fusion(ceiling1.25)","fixed XGB(descriptive)"],
        "warm":"one additional full401-query pipeline per random seed for each model, starting from raw sequences and its training-only fit/cache; include feature creation, transformations, transfers, forward, inverse-scale and aggregation; no previous-query prediction cache",
        "foundation_cache":"charge FP32 KV/feature-statistics construction completely to context fit; warm query timing alone is not a complete-flow comparison",
        "fixed_fusion":"share the three physical member fits/predictions but charge the logical reference all three full member costs plus required label-free blocks and ranks; include generatorW overhead when unchanged sequence_blocks computes it",
        "physical_accounting":"imports/CUDA startup/download and artifact I/O reported separately; per-context weight load remains in fit; CPU self+children, synchronized CUDA event fit+predict, wall time, peakRSS/VRAM, artifact bytes and completed calls all retained",
        "single_query":"preflight standalone query timings are feasibility only; primary batch is whole outer test, rank reference is defined on that whole query set",
        "hardware":"fixed RTX5090GPU0 for TabPFN and unchanged TabICL, CPU trees; no hardware-normalized speed claims"}
    splits={"development_random":{"seed_start":131001,"seed_count":30,"method":"train_test_split(test_size=0.2,random_state=outer_seed)","n_train":1603,"n_test":401},
            "development_motif":{"seed_start":133001,"seed_count":30,"method":"GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=outer_seed)","groups":"Sequence[114:119]","n_test":"whole-group dependent"},
            "conditional_confirmation_random":{"seed_start":132001,"seed_count":100,"method":"same random80/20; reserved only"}}
    plan={"plan_id":ID,"status":"FROZEN_FOR_REVIEW_NO_FORMAL_RUN","formal_development_authorized":False,
        "research_question":"Does one fixed public TabPFNv2 regressor onP12 or officially declaredC12 improve paired standalonegbsa ranking over unchanged TabICL?",
        "previous_round":{"id":old["plan_id"],"status":previous["status"],"audit":"reports/tabicl_fusion_round11_20261025/execution/independent_audit.json","decision":"retain fixedXGB+P12 and original three-member rank fusion"},
        "dataset":deepcopy(old["dataset"]),"public_model":public,"fixed_members":members,"arms":arms,
        "representations":{"P12":{"columns":48,"definition":"fixed12 design sites ascending, ACGU one-hot float32; categorical_features_indices=[]; automatic low-cardinality numeric inference disabled"},
            "C12":{"columns":12,"definition":"raw bases in ascending12 sites as pandas categorical/string columns; categorical_features_indices=0..11; no manually ordered integer base codes",
                "included":True,"required_fit_schema":list(range(12)),"unseen":"official train-fitted initial encoder=-1, missing=NaN; no fitting to query categories"}},
        "training_only_processing":{"target":"raw current-training gbsa supplied to fit; fixed official train-only mean/std(ddof0) affine normalization and raw-scale distribution-mean output; REGRESSION_Y_PREPROCESS_TRANSFORMS=[None]",
            "tabpfn":"official fit_with_cache; CPU category encoding, quantile/power/SVD presets, constant masks, imputation/standard scaling, feature-group scaling and KV context built on current training rows only; query path reuses those states",
            "tabicl":"unchanged round10/11 eight-view training-only context and processors; no cache or parameter changes",
            "trees":"unchanged train-only variable-column filter and StandardScaler; same frozen parameters and outer_seed",
            "query":"features used only for transform/forward/alignment; no queries in fitting statistics or labels in contexts",
            "categorical_presets":"fixed official shuffled ordinal categorical and onehot paths, not an assertion of exact categorical-code permutation invariance",
            "no_selection":"no innerHPO, feature/PCA dimension selection, checkpoint/view search, target-transform choice, finetuning or learned fusion"},
        "selection":{"inner_search":"none; exactly two fixed input flows under one public model specification","test_labels":"evaluation only after prediction persistence"},
        "fusion_reference":deepcopy(old["fusion"])["original_reference"],
        "fusion_details":{"formula":"mean(rankdata(member_unrounded_prediction,method='average')/n_query) for XGB,CatBoost,RF; align candidate_id+canonical_index first",
            "strata":"form original fusion once on full test set then subset; never rerank members within strata",
            "unit":"ranking_score; no energy MAE/RMSE","weights":[1/3]*3},
        "splits":splits,"evaluation":evaluation,"development_gate":gate,"cost":cost,"budget":budget,
        "confirmation":{"authorization":False,"report_qualification_only":True,"maximum_candidates":1,
            "entry":"all60 planned splits,420outputs and independent audits complete; candidate passes every frozen gate including random mean>=0.60",
            "if_two_eligible":"larger random meanSpearman; within0.001 choose smaller median complete cost; if cost tied within1e-12 chooseT_PFN_P12",
            "further_action":"no automatic100-seed run; require subsequent explicit user authorization; preserve correction family size2 and97.5% paired interval if selected later",
            "retained_mainline":"fixedXGB+P12 and original fusion until a separately authorized100-new-seed acceptance; development qualification does not open algorithm stage"},
        "stopping":{"complete_data_required":True,"no_interim_efficacy_selection":True,
            "failure":"preserve failed/pending units and logs; stop; no smaller-view, different-precision, sampled-context, CPU fallback, different checkpoint, missing-arm substitution or reduced-seed averaging",
            "no_qualifier":"COMPLETE_NO_PROMOTION; retain current mainline and end this round without more searches",
            "all_gates_but_mean_below0_60":"COMPLETE_NO_CONFIRMATION_QUALIFICATION; retain current mainline"},
        "implementation_and_audit":{"future_runner":"scripts/run_experiment.py","future_source_namespace":"scripts/reproduction/"+ID+"/",
            "future_execution_configs":"configs/experiments/"+ID+"_execution/","future_run_prefix":ID+"_",
            "future_evidence_directory":"evidence/"+ID+"/","report_directory":"reports/"+ID+"/",
            "reuse_PASS":"round10/11 unchanged TabICL/tree/label-isolation/fusion tests and member specifications; do not rerun historical experiments",
            "new_required_checks":["P12 numeric48 and declaredC12 categorical12 with training-only unseen-category handling",
                "all official preprocessing and architecture feature-statistics caches fit only training rows; adversarial query values do not refit statistics",
                "changing heldout labels cannot change state or predictions; model API receives only training labels",
                "seed-local cache, exact8 views, one weight, no gradient update; no test-context or cross-seed cache reuse",
                "candidate row permutation and exact IDs align predictions; fit schema and training-state ownership saved",
                "complete fit_with_cache cost charged before warm speed reporting; CUDA synchronization, CPU children and logical original-fusion all-member costs",
                "two corrected paired comparisons, ratio-before-median and0.60 qualification boundary"],
            "all_prediction_audit":"independently reconstruct exact outer splits and original truth,420 full prediction outputs, all metrics, distance buckets and original member rank fusion; inspect training IDs, fit schemas, resolved configs and cache ownership",
            "independent_gpu_replay_seeds":[131001,131015,131030,133001,133015,133030],
            "gpu_replay":"rebuild both TabPFN contexts and unchangedTabICL at six fixed seeds:18contexts; compare saved raw predictions(atol1e-4,rtol1e-5), original predictions remain score source",
            "tree_audit":"re-predict all180 saved tree models without refitting",
            "future_evidence":"per-cell config/data identity/environment/source records, checkpoint/state metadata, raw predictions, complete cost components, stdout and DONE; preserve failure/pending markers"},
        "scope":{"planning_only":True,"formal_development_started":False,"real_gbsa_precheck_scores":0,
            "synthetic_feasibility_completed":True,"base_environment_modified":False,"historical_artifacts_modified":False,
            "scheduled_monitoring":False,"algorithm_stage_authorized":False,"confirmation_started":False,
            "new_real_GBSA_MD_wetlab":False,"stage":"surrogate_model;0.60 remains a target without a feasibility promise"}}
    plan["dataset"]["target_processing"]="raw API input; fixed official training-only affine normalization; no nonlinear target transform"
    environment={"python":resources["python"],"executable":resources["executable"],"packages":resources["packages"],
                 "torch_cuda":resources["torch_cuda"],"base_environment_modified":False,
                 "source_import":"pinned round12 official source; unchanged pinned round10TabICL in isolated respective model processes",
                 "runtime_environment":{"PYTHONHASHSEED":"0","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","TABPFN_DISABLE_TELEMETRY":"1","DO_NOT_TRACK":"1"}}
    CONFIG.mkdir(parents=True)
    for name,value in {"frozen_plan.json":plan,"public_model.json":public,"fixed_members.json":members,
                       "environment_lock.json":environment,"resource_budget.json":budget,
                       "seed_manifest.json":{"plan_id":ID,"seeds":SEEDS,"inventory":inventory}}.items():dump(CONFIG/name,value)
    for phase,split in splits.items():
        development=phase.startswith("development")
        dump(CONFIG/(phase+".json"),{"status":"RESERVED_NOT_AUTHORIZED","runnable":False,"dataset_id":active["dataset_id"],
             "plan":"configs/experiments/"+ID+"/frozen_plan.json","phase":phase,"split":split,
             "output_arms":[a["id"] for a in arms] if development else ["selected_TabPFN","T_TABICL","B_XGB","B_CAT","B_RF","B_FUSION"],
             "expected_output_cells":210 if development else 600,"future_runner":"scripts/run_experiment.py",
             "future_entrypoint":"scripts/reproduction/"+ID+"/benchmark.py","future_run_id":ID+"_"+phase})
    with (CONFIG/"recipes.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["recipe_id","role","features","members","unit","promotable"]);writer.writeheader()
        for arm in arms:
            writer.writerow({"recipe_id":arm["id"],"role":arm["kind"],
                "features":arm.get("features",members.get(arm["id"],{}).get("features","member ranks")),
                "members":";".join(arm.get("members",[arm["id"]])),"unit":"rank_score" if arm["id"]=="B_FUSION" else "gbsa",
                "promotable":arm["promotable"]})
    dump(REPORT/"planning_acceptance.json",{"status":"PASS_REVIEW_ONLY","formal_development_started":False,
        "candidate_count":2,"primary_comparison_count":2,"development_splits":60,"planned_outputs":420,
        "seed_inventory_files":inventory["existing_config_files_examined"],"seed_overlaps":[],
        "synthetic_feasibility":"preflight_train_only_cache/forward_check.json","real_gbsa_precheck_scores":0,
        "runnable_configs":0,"historical_source_or_freeze_changed":False,"environment_modified":False})
    print(json.dumps({"plan":str(CONFIG/"frozen_plan.json"),"status":plan["status"],"seeds":{k:[min(v),max(v)] for k,v in SEEDS.items()}},ensure_ascii=False))


if __name__=="__main__":main()
