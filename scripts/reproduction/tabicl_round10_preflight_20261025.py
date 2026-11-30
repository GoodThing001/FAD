"""Pinned TabICLv2 asset, resource and synthetic-target feasibility checks."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/tabicl_round10_20261025/preflight"
EXTERNAL=ROOT/"external/tabicl_round10_20261025"
COMMIT="c91f00df184a5097e584cb376f7e699e9f3444c4"
REVISION="4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
WEIGHT="tabicl-regressor-v2-20260212.ckpt"
SHA="0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
POSITIONS=[115,116,117,118,119,133,134,135,136,137,138,139]
PARAMETERS={"n_estimators":8,"norm_methods":["none","power"],"feat_shuffle_method":"latin",
    "outlier_threshold":4.0,"batch_size":1,"kv_cache":False,"allow_auto_download":False,
    "checkpoint_version":WEIGHT,"device":"cuda:0","use_amp":False,"use_fa3":False,
    "offload_mode":False,"disk_offload_dir":None,"n_jobs":1,"verbose":False,"inference_config":None}


def write(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(value,ensure_ascii=False),flush=True)


def resources():
    import psutil
    import torch
    packages={}
    for name in ("torch","numpy","pandas","scipy","scikit-learn","xgboost","catboost","einops","psutil","tqdm","huggingface-hub","tokenizers"):
        try:
            packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name]=None
    active=[]
    for process in psutil.process_iter(["cmdline"]):
        command=" ".join(process.info["cmdline"] or [])
        if str(ROOT) in command and ("run_experiment.py" in command or "joblib" in command):
            active.append({"pid":process.pid,"command":command[:220]})
    gpu=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total,memory.free,utilization.gpu","--format=csv,noheader,nounits"],capture_output=True,text=True)
    write("resources.json",{"checked_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "python":sys.version,"executable":sys.executable,"platform":platform.platform(),
        "logical_cpus":os.cpu_count(),"load":os.getloadavg(),"available_ram_gib":psutil.virtual_memory().available/2**30,
        "disk_free_gib":psutil.disk_usage(ROOT).free/2**30,"gpu_csv":gpu.stdout.strip(),
        "packages":packages,"cuda_available":torch.cuda.is_available(),"torch_cuda":torch.version.cuda,
        "active_project_training":active})


def prepare():
    EXTERNAL.mkdir(parents=True,exist_ok=True)
    archive=EXTERNAL/f"tabicl-{COMMIT}.zip"
    source=EXTERNAL/f"tabicl-{COMMIT}"
    if not source.exists():
        if not archive.exists():
            urllib.request.urlretrieve(f"https://codeload.github.com/soda-inria/tabicl/zip/{COMMIT}",archive)
        with zipfile.ZipFile(archive) as package:
            package.extractall(EXTERNAL)
    url=f"https://huggingface.co/jingang/TabICL/resolve/{REVISION}/{WEIGHT}"
    location=EXTERNAL/WEIGHT
    started=time.perf_counter()
    if not location.exists():
        temporary=location.with_suffix(".part")
        with urllib.request.urlopen(url,timeout=90) as stream,temporary.open("wb") as target:
            for chunk in iter(lambda:stream.read(1024*1024),b""):
                target.write(chunk)
        temporary.replace(location)
    digest=hashlib.sha256(location.read_bytes()).hexdigest()
    if digest!=SHA or location.stat().st_size!=114324594:
        raise ValueError("pinned_public_regression_weight_identity")
    write("official_assets.json",{"status":"PUBLIC_REGRESSION_WEIGHT_VERIFIED","source_repository":"https://github.com/soda-inria/tabicl",
        "source_commit":COMMIT,"source_path":str(source.relative_to(ROOT)),"weight_repository":"jingang/TabICL",
        "weight_revision":REVISION,"weight_url":url,"weight_path":str(location.relative_to(ROOT)),
        "weight_sha256":digest,"weight_bytes":location.stat().st_size,
        "download_or_verification_seconds":time.perf_counter()-started,"formal_development_started":False})


def forward():
    import numpy as np
    import pandas as pd
    import psutil
    import torch
    source=EXTERNAL/f"tabicl-{COMMIT}"
    sys.path.insert(0,str(source/"src"))
    from tabicl import TabICLRegressor
    from tabicl.__about__ import __version__
    from tabicl._sklearn.preprocessing import TransformToNumerical
    from sklearn.model_selection import train_test_split

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_required_for_frozen_preflight")
    categories=pd.DataFrame({"site":pd.Series(list("ACGU")*8,dtype="category")})
    categorical_encoder=TransformToNumerical().fit(categories)
    converted=categorical_encoder.transform(categories)
    write("category_handling.json",{"status":"VERIFIED_ORDINAL_NUMERIC_PATH","source_commit":COMMIT,
        "input_dtype":"pandas category","sample_values":list("ACGU"),
        "transformed_first_four":converted[:4].ravel().tolist(),
        "categorical_transformer":type(categorical_encoder.tfm_.named_transformers_["categorical"]).__name__,
        "C12_in_development":False,"reason":"official category preprocessing uses OrdinalEncoder then the shared numerical pipeline; P12 is the nominal one-hot input"})

    frame=pd.read_csv(ROOT/"data/latest_20261021/dataset.csv",usecols=["candidate_id","Sequence"])
    codes=np.array([["ACGU".index(s[p-1]) for p in POSITIONS] for s in frame.Sequence])
    x=np.eye(4,dtype=np.float32)[codes].reshape(len(frame),48)
    train,test=train_test_split(np.arange(len(frame)),test_size=.2,random_state=20261025)
    synthetic=np.random.default_rng(20261025).normal(size=len(train)).astype(np.float32)
    params=dict(PARAMETERS,model_path=str(EXTERNAL/WEIGHT),random_state=20261025)
    estimator=TabICLRegressor(**params)
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    with torch.inference_mode():
        estimator.fit(x[train],synthetic)
    torch.cuda.synchronize()
    fit_seconds=time.perf_counter()-started
    def timed(query):
        torch.cuda.synchronize()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        clock=time.perf_counter()
        a.record()
        with torch.inference_mode():
            prediction=estimator.predict(query,output_type="mean")
        b.record();b.synchronize()
        return np.asarray(prediction),time.perf_counter()-clock,a.elapsed_time(b)/1000
    first,predict_seconds,gpu_seconds=timed(x[test])
    repeat,repeat_seconds,_=timed(x[test])
    single,single_seconds,_=timed(x[test[:1]])
    if first.shape!=(401,) or not np.isfinite(first).all():
        raise ValueError("mean_prediction_contract")
    repeat_difference=float(np.max(abs(first-repeat)))
    batch_difference=float(abs(first[0]-single[0]))
    if repeat_difference>1e-4 or batch_difference>1e-4:
        raise ValueError("fixed_FP32_repeat_or_single_batch_contract")
    if not np.isclose(estimator.y_scaler_.mean_[0],synthetic.astype(float).mean(),atol=1e-10):
        raise ValueError("training_only_target_scaler")
    peak=torch.cuda.max_memory_allocated()/2**30
    import resource
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    if peak>24 or rss>16 or fit_seconds+predict_seconds+repeat_seconds+single_seconds>600:
        raise RuntimeError("preflight_resource_budget")
    write("forward_check.json",{"status":"PASS_SYNTHETIC_TARGET_ONLY","source_commit":COMMIT,
        "source_version":__version__,"source_module":str(source/"src/tabicl"),"target_column_read":False,
        "real_gbsa_labels_used":False,"real_gbsa_metrics_computed":False,"formal_development_started":False,
        "preflight_split_seed":20261025,"synthetic_target_rng_seed":20261025,
        "n_train":len(train),"n_test":len(test),"input_dimensions":48,"parameters":PARAMETERS,
        "model_parameters":sum(p.numel() for p in estimator.model_.parameters()),
        "fit_including_weight_load_and_training_preprocessing_seconds":fit_seconds,
        "first_predict_401_seconds":predict_seconds,"gpu_elapsed_first_predict_seconds":gpu_seconds,
        "repeated_predict_401_seconds":repeat_seconds,"single_query_seconds":single_seconds,
        "repeat_max_abs_difference":repeat_difference,"single_batch_max_abs_difference":batch_difference,
        "peak_allocated_vram_gib":peak,"peak_process_rss_gib":rss,
        "model_training_mode":estimator.model_.training,"weight_updates":False,
        "target_normalization":"official train-only affine StandardScaler, predictions inverse-transformed to raw scale",
        "projected_60_context_fit_first_predict_seconds":60*(fit_seconds+predict_seconds)})
    del estimator
    gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("resources","prepare","forward"))
    args=parser.parse_args()
    {"resources":resources,"prepare":prepare,"forward":forward}[args.mode]()
