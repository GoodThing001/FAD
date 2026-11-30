"""Official assets, unchanged-environment resources and synthetic-target feasibility."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/tabpfn_round12_20261025/preflight"
EXTERNAL = ROOT / "external/tabpfn_round12_20261025"
COMMIT = "8c58dfef52c40a7b121a7ae90c23cdeef393afeb"
WEIGHT = "tabpfn-v2-regressor.ckpt"
WEIGHT_SHA = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
WEIGHT_URL = "https://storage.googleapis.com/tabpfn-v2-model-files/05152025/" + WEIGHT
POSITIONS = [115,116,117,118,119,133,134,135,136,137,138,139]
PARAMETERS = {"n_estimators":8,"auto_scale_n_estimators":False,
              "softmax_temperature":0.9,"average_before_softmax":False,
              "device":"cuda:0","ignore_pretraining_limits":False,
              "fit_mode":"fit_preprocessors","memory_saving_mode":False,
              "keep_cache_on_device":True,"kv_cache_precision":None,
              "n_preprocessing_jobs":1,"differentiable_input":False,"show_progress_bar":False}
INFERENCE = {"REGRESSION_Y_PREPROCESS_TRANSFORMS":[None],
             "MIN_UNIQUE_FOR_NUMERICAL_FEATURES":0,"FINGERPRINT_FEATURE":False,
             "POLYNOMIAL_FEATURES":"no","SUBSAMPLE_SAMPLES":None}


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(value, ensure_ascii=False), flush=True)


def resources():
    import psutil
    import torch
    names = ["tabpfn","torch","numpy","pandas","scipy","scikit-learn","xgboost","catboost",
             "safetensors","pydantic","pydantic-settings","lightgbm","einops","huggingface-hub",
             "typing-extensions","joblib","tqdm","filelock","psutil"]
    packages = {}
    for name in names:
        try: packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError: packages[name] = None
    processes = []
    for process in psutil.process_iter(["pid","cmdline"]):
        command = " ".join(process.info["cmdline"] or [])
        if str(ROOT) in command and any(x in command for x in ("run_experiment.py","joblib","development.py")):
            processes.append({"pid":process.pid,"command":command[:250]})
    gpu = subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
                          "--format=csv,noheader,nounits"],capture_output=True,text=True)
    save("resources.json", {"checked_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
         "python":sys.version,"executable":sys.executable,"platform":platform.platform(),
         "logical_cpus":os.cpu_count(),"load":os.getloadavg(),
         "available_ram_gib":psutil.virtual_memory().available/2**30,
         "disk_free_gib":psutil.disk_usage(ROOT).free/2**30,"gpu_csv":gpu.stdout.strip(),
         "cuda_available":torch.cuda.is_available(),"torch_cuda":torch.version.cuda,
         "packages":packages,"tabpfn_installed_requirements":metadata.requires("tabpfn"),
         "active_project_training":processes,"environment_modified":False})


def download(url, destination):
    request = urllib.request.Request(url, headers={"User-Agent":"FAD-round12-asset-check"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as target:
        for chunk in iter(lambda:response.read(1024*1024), b""): target.write(chunk)


def prepare():
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    archive = EXTERNAL/f"tabpfn-{COMMIT}.zip"
    source = EXTERNAL/f"tabpfn-{COMMIT}"
    if not source.exists():
        if not archive.exists():
            download(f"https://api.github.com/repos/PriorLabs/TabPFN/zipball/{COMMIT}",archive)
        with zipfile.ZipFile(archive) as package:
            top = package.namelist()[0].split("/")[0]
            package.extractall(EXTERNAL)
        (EXTERNAL/top).rename(source)
    location = EXTERNAL/WEIGHT
    if not location.exists():
        partial = EXTERNAL/(WEIGHT+".part")
        download(WEIGHT_URL, partial)
        partial.replace(location)
    digest = hashlib.sha256(location.read_bytes()).hexdigest()
    if digest != WEIGHT_SHA: raise ValueError("official_pinned_weight_mismatch")
    save("official_assets.json", {"status":"PINNED_PUBLIC_V2_REGRESSION_ASSET_VERIFIED",
         "source_repository":"https://github.com/PriorLabs/TabPFN","source_tag":"v8.2.0",
         "source_commit":COMMIT,"source_path":source.relative_to(ROOT).as_posix(),
         "weight_repository":"Prior-Labs/TabPFN-v2-reg",
         "weight_hf_revision":"a49ec0747ef5c0c5f779e96687893e526448fa6a",
         "weight_filename":WEIGHT,"weight_url":WEIGHT_URL,
         "weight_path":location.relative_to(ROOT).as_posix(),"weight_sha256":digest,
         "weight_bytes":location.stat().st_size,"access":"official unauthenticated v2 mirror; no login or gate acceptance",
         "license":"Prior Labs License v1.1; Apache2-derived with additional attribution",
         "source_license":"Prior Labs License v1.2; Apache2-derived with additional attribution",
         "environment_modified":False,"formal_development_started":False})


def forward():
    import numpy as np
    import pandas as pd
    import resource
    import torch
    from sklearn.model_selection import train_test_split

    source = EXTERNAL/f"tabpfn-{COMMIT}"
    sys.path.insert(0,str(source/"src"))
    from tabpfn import TabPFNRegressor
    from tabpfn.preprocessing.datamodel import FeatureModality
    from tabpfn.preprocessing.modality_detection import detect_feature_modalities
    from tabpfn.preprocessing.clean import clean_data
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError("frozen_GPU_path_required")
    save("synthetic_protocol.json", {"frozen_before_forward":True,"checkpoint":WEIGHT,
         "parameters":PARAMETERS,"inference_overrides":INFERENCE,"precision":"torch.float32",
         "preflight_split_seed":2026102512,"synthetic_label_seed":2026102512,
         "n_train":1603,"n_query":401,"arms":["P12","C12"],"context_fits_max":2,
         "predict_calls_max":8,"logical_views_max":64,"wall_seconds_max":600,
         "peak_allocated_or_reserved_vram_gib_max":24,"peak_rss_gib_max":16,
         "real_label_columns_read":[],"performance_scores_computed":False,
         "category_admission":"all12 declared columns must be categorical in fitted schema",
         "failure_action":"preserve evidence; no version, view or precision substitution",
         "round12_total_preflight_limit":{"context_fits":4,"predict_calls":16,"logical_views":128},
         "all_context_adaptation_must_use_training_rows_only":PARAMETERS["fit_mode"]=="fit_with_cache"})
    frame=pd.read_csv(ROOT/"data/latest_20261021/dataset.csv",usecols=["candidate_id","Sequence"])
    codes=np.array([["ACGU".index(s[p-1]) for p in POSITIONS] for s in frame.Sequence],dtype=np.int8)
    p12=np.eye(4,dtype=np.float32)[codes].reshape(len(frame),48)
    c12=pd.DataFrame({f"site_{p}":frame.Sequence.str[p-1].astype("category") for p in POSITIONS})
    train,test=train_test_split(np.arange(len(frame)),test_size=.2,random_state=2026102512)
    synthetic=np.random.default_rng(2026102512).normal(size=len(train))
    fake_train=np.array([[a,b] for a,b in zip(list("ACG")*12,list("CGA")*12)],dtype=object)
    schema=detect_feature_modalities(fake_train,["a","b"],min_samples_for_inference=100,
             max_unique_for_category=30,min_unique_for_numerical=0,provided_categorical_indices=[0,1])
    _,encoder,_=clean_data(X=fake_train,feature_schema=schema,passthrough_inf=False)
    unknown=encoder.transform(pd.DataFrame([["U","U"]],dtype="category"))
    if not np.equal(unknown,-1).all():raise ValueError("unseen_category_training_only_encoder")
    save("category_contract.json", {"status":"PASS_OFFICIAL_DECLARED_CATEGORY_INTERFACE",
         "source_commit":COMMIT,"constructor_argument":"categorical_features_indices",
         "C12_input":"12 pandas categorical string columns; positions115-119/133-139 explicitly declared0-11",
         "P12_input":"48 float32 ACGU one-hot columns; no inferred categorical columns",
         "MIN_UNIQUE_FOR_NUMERICAL_FEATURES":0,"category_unknown":"training-fitted official initial encoder maps unseen query categories to -1; missing values remain NaN",
         "unknown_category_probe_pass":True,"manual_ordinal_numeric_codes":False,
         "official_encoding":"v2 fixed presets use shuffled categorical ordinal coding and one-hot coding; no promise of exact recoding invariance"})
    checks=[];predictions={"train_indices":train,"query_indices":test,"synthetic_train_labels":synthetic}
    begin=time.perf_counter()
    for arm in ("P12","C12"):
        raw=p12 if arm=="P12" else c12
        subset=lambda indices:raw[indices] if arm=="P12" else raw.iloc[indices]
        params=dict(PARAMETERS,model_path=str(EXTERNAL/WEIGHT),random_state=2026102512,
                    categorical_features_indices=[] if arm=="P12" else list(range(12)),
                    inference_precision=torch.float32,inference_config=dict(INFERENCE))
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        estimator=TabPFNRegressor(**params)
        started=time.perf_counter()
        with torch.inference_mode():estimator.fit(subset(train),synthetic)
        torch.cuda.synchronize();fit_seconds=time.perf_counter()-started
        categories=estimator.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)
        if categories != ([] if arm=="P12" else list(range(12))):raise ValueError("fitted_category_schema")
        if estimator.n_estimators_!=8 or len(estimator.models_)!=1:raise ValueError("fixed_views_one_checkpoint")
        if abs(estimator.y_train_mean_-synthetic.mean())>1e-6 or abs(estimator.y_train_std_-synthetic.std())>1e-6:
            raise ValueError("current_training_only_target_statistics")
        def timed(query):
            torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            clock=time.perf_counter();a.record()
            with torch.inference_mode():v=np.asarray(estimator.predict(query,output_type="mean"))
            b.record();b.synchronize()
            return v,time.perf_counter()-clock,a.elapsed_time(b)/1000
        first,first_s,gpu_s=timed(subset(test))
        repeat,repeat_s,_=timed(subset(test))
        single,single_s,_=timed(subset(test[:1]))
        permuted,permuted_s,_=timed(subset(test[::-1]))
        differences={"repeat":float(abs(first-repeat).max()),"single_batch":float(abs(first[:1]-single).max()),
                     "query_permutation":float(abs(first-permuted[::-1]).max())}
        if first.shape!=(401,) or not np.isfinite(first).all() or max(differences.values())>1e-4:
            raise ValueError({"prediction_contract":differences})
        peak_alloc=torch.cuda.max_memory_allocated()/2**30
        peak_reserved=torch.cuda.max_memory_reserved()/2**30
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
        if max(peak_alloc,peak_reserved)>24 or rss>16 or time.perf_counter()-begin>600:
            raise RuntimeError("frozen_synthetic_resource_budget")
        record={"arm":arm,"status":"PASS_SYNTHETIC_TARGET_ONLY","input_dimensions":raw.shape[1],
             "fitted_categorical_indices":categories,"n_estimators_actual":estimator.n_estimators_,
             "checkpoint_models":len(estimator.models_),"context_fit_including_weight_load_seconds":fit_seconds,
             "first_predict401_seconds":first_s,"first_gpu_elapsed_seconds":gpu_s,"repeat401_seconds":repeat_s,
             "single_query_seconds":single_s,"permuted401_seconds":permuted_s,"max_abs_differences":differences,
             "peak_allocated_vram_gib":peak_alloc,"peak_reserved_vram_gib":peak_reserved,"peak_process_rss_gib":rss,
             "training_target_mean":estimator.y_train_mean_,"training_target_std_ddof0":estimator.y_train_std_,
             "inference_config_resolved":asdict(estimator.inference_config_),
             "model_training_modes":[m.training for m in estimator.models_],"weight_updates":False}
        checks.append(record);predictions[arm+"_prediction"]=first
        save("synthetic_"+arm+".json",record)
        del estimator;gc.collect();torch.cuda.empty_cache()
    np.savez_compressed(OUT/"synthetic_predictions.npz",**predictions)
    save("forward_check.json", {"status":"PASS_SYNTHETIC_TARGET_ONLY","source_commit":COMMIT,
         "imported_module":str(sys.modules['tabpfn'].__file__),"source_version":"8.2.0",
         "label_columns_read":[],"real_gbsa_labels_used":False,"real_gbsa_metrics_computed":False,
         "formal_development_started":False,"environment_modified":False,"n_train":len(train),"n_query":len(test),
         "arms":checks,"context_fits":2,"predict_calls":8,"logical_views":64,
         "total_wall_seconds":time.perf_counter()-begin,
         "scope":"input/API/resource feasibility only; no predictive-accuracy or gate evaluation"})


def forward_cache():
    global OUT
    OUT=ROOT/"reports/tabpfn_round12_20261025/preflight_train_only_cache"
    PARAMETERS["fit_mode"]="fit_with_cache"
    forward()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("resources","prepare","forward","forward_cache"))
    args = parser.parse_args()
    {"resources":resources,"prepare":prepare,"forward":forward,"forward_cache":forward_cache}[args.mode]()
