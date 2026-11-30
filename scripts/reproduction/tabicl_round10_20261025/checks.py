"""Implementation contracts using synthetic labels and one tiny official context."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

from scripts.reproduction.tabicl_round10_20261025.common import context,p12,outer_split,save_json
from scripts.reproduction.tabicl_round10_20261025.model import Runtime,Recorder,fitted_state


def main():
    runtime=Runtime()
    rng=np.random.default_rng(20261025)
    codes=rng.integers(0,4,size=(64,12))
    sequences=[]
    for row in codes:
        seq=list("A"*149)
        for position,base in zip([115,116,117,118,119,133,134,135,136,137,138,139],row):
            seq[position-1]="ACGU"[base]
        sequences.append("".join(seq))
    frame=pd.DataFrame({"Sequence":sequences,"gbsa":rng.normal(size=64)})
    train,test=np.arange(48),np.arange(48,64)
    a,y,b=context(frame,train,test)
    assert a.shape==(48,48) and a.dtype==np.float32
    assert np.array_equal(a.reshape(48,12,4).argmax(2),codes[train])
    assert np.array_equal(a.reshape(48,12,4).sum(2),np.ones((48,12)))
    perturbed=frame.copy();perturbed.loc[test,"gbsa"]+=10000
    other=context(perturbed,train,test)
    assert all(np.array_equal(x,z) for x,z in zip((a,y,b),other))
    model=runtime.estimator(20261025)
    started=time.perf_counter()
    with runtime.torch.inference_mode():
        model.fit(a,y)
    assert model.model_.max_classes==0 and not model.model_.training
    assert np.allclose(model.y_scaler_.mean_,y.astype(np.float32).astype(float).mean(),atol=1e-10)
    state=fitted_state(model,20261025,train,test)
    original_means={k:obj.standard_scaler_.mean_.copy() for k,obj in state["preprocessors"].items()}
    transformed=model.X_encoder_.transform(a)
    active=model.ensemble_generator_.unique_filter_.features_to_keep_
    for method,obj in model.ensemble_generator_.preprocessors_.items():
        assert np.allclose(obj.standard_scaler_.mean_,transformed[:,active].mean(0),atol=1e-8)
    model.ensemble_generator_.transform(1-b,mode="both")
    assert all(np.array_equal(obj.standard_scaler_.mean_,original_means[k]) for k,obj in model.ensemble_generator_.preprocessors_.items())
    recorder=Recorder(model)
    with runtime.torch.inference_mode():
        output,views=recorder.predict(b,True)
        repeat,_=recorder.predict(b)
        single,_=recorder.predict(b[:1])
    assert np.allclose(output,views["raw"].mean(0),atol=1e-6)
    assert np.allclose(output,repeat,atol=1e-4) and abs(single[0]-output[0])<=1e-4
    assert recorder.predict_calls==3 and recorder.logical_views==24
    for phase in ("random","motif"):
        first=outer_split(sequences,20261025,phase)
        second=outer_split(sequences,20261025,phase)
        assert all(np.array_equal(x,z) for x,z in zip(first,second))
        if phase=="motif":
            assert set(sequences[i][114:119] for i in first[0]).isdisjoint(sequences[i][114:119] for i in first[1])
    result={"status":"PASS","tests":["P12_coordinates_and_nominal_encoding","outer_test_label_isolation",
        "training_only_feature_and_target_states","query_does_not_refit_preprocessing","official_regression_checkpoint",
        "eight_view_capture_inverse_and_mean","single_batch_and_repeat_consistency","shared_random_and_group_splits"],
        "synthetic_context_fits":1,"synthetic_predict_calls":3,"synthetic_logical_view_forwards":24,
        "real_gbsa_values_used":False,"frozen_inference_kwargs_changed":False,"seconds":time.perf_counter()-started}
    recorder.close()
    save_json(ROOT/"reports/tabicl_round10_20261025/execution/implementation_checks.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
