"""Pinned official model with read-only recording of computed ensemble outputs."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.metadata
from pathlib import Path
import sys
import time

import numpy as np

from .common import ROOT,plan


class Runtime:
    def __init__(self):
        started=time.perf_counter()
        self.spec=plan()["public_model"]
        sys.path.insert(0,str(ROOT/self.spec["source_path"]/"src"))
        import torch
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        self.torch=torch
        self.cls=TabICLRegressor
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if __version__!=self.spec["wrapper_version"]:
            raise ValueError("pinned_wrapper_version")
        locked=__import__("json").loads((ROOT/"configs/experiments/tabicl_round10_20261025/environment_lock.json").read_text(encoding="utf-8"))
        packages={name:importlib.metadata.version(name) for name in locked["packages"]}
        if packages!=locked["packages"]:
            raise ValueError("frozen_environment_changed")
        weight=ROOT/self.spec["weight_path"]
        clock=time.perf_counter()
        if hashlib.sha256(weight.read_bytes()).hexdigest()!=self.spec["weight_sha256"]:
            raise ValueError("pinned_regression_weight")
        verification=time.perf_counter()-clock
        clock=time.perf_counter()
        torch.cuda.init();torch.cuda.synchronize()
        self.startup={"runtime_setup_seconds":time.perf_counter()-started,"weight_validation_seconds":verification,
            "cuda_setup_seconds":time.perf_counter()-clock,"packages":packages,"wrapper_version":__version__}

    def estimator(self,seed):
        params=dict(self.spec["model_kwargs"],model_path=str(ROOT/self.spec["weight_path"]),random_state=int(seed))
        return self.cls(**params)


class Recorder:
    def __init__(self,estimator):
        self.estimator=estimator
        self.parts=[]
        self.forward_count=0
        self.predict_calls=0
        self.logical_views=0
        self.capture=False
        original=estimator._batch_forward
        def recorded(*args,**kwargs):
            output=original(*args,**kwargs)
            if self.capture:
                self.parts.append(np.asarray(output).copy())
            return output
        estimator._batch_forward=recorded
        self.original_forward=estimator.model_._inference_forward
        def counted(*args,**kwargs):
            result=self.original_forward(*args,**kwargs)
            self.forward_count+=int(args[0].shape[0])
            return result
        estimator.model_._inference_forward=counted

    def predict(self,x,capture=False):
        self.parts=[]
        self.capture=capture
        before=self.forward_count
        output=np.asarray(self.estimator.predict(x,output_type="mean"))
        actual=self.forward_count-before
        self.predict_calls+=1
        self.logical_views+=actual
        if actual!=8 or output.shape!=(len(x),) or not np.isfinite(output).all():
            raise ValueError("complete_eight_view_prediction_contract")
        if not capture:
            return output,None
        scaled=np.concatenate(self.parts,axis=0)
        if scaled.shape!=(8,len(x)):
            raise ValueError("eight_view_capture_shape")
        raw=self.estimator.y_scaler_.inverse_transform(scaled.reshape(-1,1)).reshape(8,len(x))
        if not np.allclose(raw.mean(0),output,atol=1e-6,rtol=1e-6):
            raise ValueError("official_view_mean_reconstruction")
        return output,{"scaled":scaled,"raw":raw}

    def close(self):
        self.estimator.model_._inference_forward=self.original_forward


def fitted_state(estimator,seed,train,test):
    generator=estimator.ensemble_generator_
    preprocessors=deepcopy(generator.preprocessors_)
    for obj in preprocessors.values():
        del obj.X_transformed_
    views=[]
    for method,patterns in generator.feature_shuffles_.items():
        views.extend({"normalization":method,"feature_permutation":list(pattern)} for pattern in patterns)
    if len(views)!=8:
        raise ValueError("frozen_view_inventory")
    return {"seed":seed,"train":train,"test":test,"X_encoder":estimator.X_encoder_,
        "unique_filter":generator.unique_filter_,"preprocessors":preprocessors,"y_scaler":estimator.y_scaler_,
        "views":views,"source_checkpoint":str(Path(estimator.model_path_).relative_to(ROOT)),
        "model_config":estimator.model_config_,"kwargs":{**plan()["public_model"]["model_kwargs"],"random_state":seed}}
