"""Pinned official TabPFN with training-local schema and feature-statistics evidence."""
from __future__ import annotations
from dataclasses import asdict
from copy import deepcopy
import gc
import json
import hashlib
import importlib.metadata
import sys
import time
import numpy as np
import pandas as pd
from .common import ROOT,plan,p12


def representation(sequences,arm):
    if arm=="T_PFN_P12":return p12(sequences)
    sites=plan()["dataset"]["positions_1_based"]
    dtype=pd.CategoricalDtype(categories=list("ACGU"),ordered=False)
    return pd.DataFrame({f"site_{site}":pd.Series([s[site-1] for s in sequences],dtype=dtype) for site in sites})


def subset(x,indices):return x.iloc[indices].copy() if isinstance(x,pd.DataFrame) else x[indices]


class Runtime:
    def __init__(self):
        from .common import save_json
        started=time.perf_counter();self.spec=plan()["public_model"]
        sys.path.insert(0,str(ROOT/self.spec["source_path"]/"src"))
        import torch
        import tabpfn
        self.torch=torch;self.cls=tabpfn.TabPFNRegressor
        if str(ROOT/self.spec["source_path"]) not in tabpfn.__file__:raise ValueError("fixed_official_source_import")
        locked=__import__('json').loads((ROOT/'configs/experiments/tabpfn_round12_20261025/environment_lock.json').read_text())
        packages={name:importlib.metadata.version(name) for name in locked['packages']}
        if packages!=locked['packages']:raise ValueError("fixed_environment")
        if hashlib.sha256((ROOT/self.spec['weight_path']).read_bytes()).hexdigest()!=self.spec['weight_sha256']:
            raise ValueError("fixed_regression_checkpoint")
        torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.init();torch.cuda.synchronize()
        self.startup={"runtime_setup_seconds":time.perf_counter()-started,"packages":packages,"source_commit":self.spec['source_commit']}

    def estimator(self,seed,arm):
        options=dict(self.spec['constructor_kwargs'],model_path=str(ROOT/self.spec['weight_path']),
            inference_precision=self.torch.float32,random_state=int(seed),
            inference_config=deepcopy(self.spec['inference_overrides']),
            categorical_features_indices=[] if arm=='T_PFN_P12' else list(range(12)))
        return self.cls(**options)


def cache_statistics(model):
    return [{key:value.detach().cpu().numpy().copy() for key,value in cache.feature_cache.items()}
            for cache in model.executor_.kv_caches]


def same_statistics(a,b):
    return len(a)==len(b) and all(x.keys()==y.keys() and all(np.array_equal(x[k],y[k],equal_nan=True) for k in x) for x,y in zip(a,b))


def validate_fit(model,raw,y):
    from tabpfn.preprocessing.datamodel import FeatureModality
    categories=model.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)
    expected=[] if not isinstance(raw,pd.DataFrame) else list(range(12))
    if categories!=expected:raise ValueError("declared_category_schema")
    if model.n_estimators_!=8 or len(model.models_)!=1 or len(model.executor_.kv_caches)!=8:
        raise ValueError("fixed_eight_views_one_checkpoint")
    if model.fit_mode!='fit_with_cache' or any(m.training for m in model.models_):raise ValueError("frozen_training_cache_eval")
    if not np.isclose(model.y_train_mean_,np.mean(y),atol=1e-9,rtol=1e-9) or not np.isclose(model.y_train_std_,np.std(y),atol=1e-9,rtol=1e-9):
        raise ValueError("training_only_target_statistics")
    if json.loads(json.dumps(asdict(model.inference_config_)))!=plan()['public_model']['resolved_inference_config']:
        raise ValueError("resolved_fixed_inference_configuration")
    for member in model.executor_.ensemble_members:
        if len(member.X_train)!=len(y) or len(member.y_train)!=len(y):raise ValueError("complete_training_context")


def fitted_state(model,seed,arm,train,test):
    from tabpfn.preprocessing.datamodel import FeatureModality
    members=[]
    for member in model.executor_.ensemble_members:
        members.append({"config":deepcopy(member.config),"cpu_preprocessor":deepcopy(member.cpu_preprocessor),
            "X_train":np.asarray(member.X_train).copy(),"y_train":np.asarray(member.y_train).copy(),
            "feature_schema":deepcopy(member.feature_schema)})
    return {"seed":seed,"arm":arm,"train":train,"test":test,"n_estimators":model.n_estimators_,
        "fit_mode":model.fit_mode,"categorical_indices":model.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL),
        "input_schema":deepcopy(model.inferred_feature_schema_),"ordinal_encoder":deepcopy(model.ordinal_encoder_),
        "target_mean":model.y_train_mean_,"target_std":model.y_train_std_,
        "members":members,"feature_statistics":cache_statistics(model),"inference_config":asdict(model.inference_config_),
        "checkpoint":plan()['public_model']['weight_path'],"source_commit":plan()['public_model']['source_commit'],
        "constructor_kwargs":plan()['public_model']['constructor_kwargs'],"cache_owner_seed":seed,"cache_owner_arm":arm}


class Recorder:
    def __init__(self,model):
        self.model=model;self.calls=0;self.views=0;self.actual=0
        self.original=model.models_[0].forward
        def recorded(*args,**kwargs):
            if kwargs.get('kv_cache') is None:raise ValueError("query_must_reuse_training_cache")
            self.actual+=1
            return self.original(*args,**kwargs)
        model.models_[0].forward=recorded

    def predict(self,raw):
        before=self.actual;values=np.asarray(self.model.predict(raw,output_type='mean'),float)
        used=self.actual-before
        if used!=8 or values.shape!=(len(raw),) or not np.isfinite(values).all():raise ValueError("complete_eight_query_views")
        self.calls+=1;self.views+=used
        return values

    def close(self):self.model.models_[0].forward=self.original


def release(model,torch):
    del model;gc.collect();torch.cuda.empty_cache()
