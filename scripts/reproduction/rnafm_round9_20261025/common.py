"""Training-local transforms, split contracts, and controlled ridge selection."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import pearsonr, rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[3]
POSITIONS = np.array([115,116,117,118,119,133,134,135,136,137,138,139])
LAMBDA = (0.001, 0.01, 0.1, 1.0)
BLOCKS = ("pretrained_ORDERED", "pretrained_FRAGMENT_POOL", "random_ORDERED", "random_FRAGMENT_POOL")
ARMS = {"H_P12": ("P12",), "PT_ORDERED": (BLOCKS[0],), "PT_POOL": (BLOCKS[1],),
        "P12_PT_ORDERED": ("P12", BLOCKS[0]), "P12_PT_POOL": ("P12", BLOCKS[1]),
        "RND_ORDERED": (BLOCKS[2],), "RND_POOL": (BLOCKS[3],),
        "P12_RND_ORDERED": ("P12", BLOCKS[2]), "P12_RND_POOL": ("P12", BLOCKS[3])}


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


def save_csv(path: Path, frame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g")
    temporary.replace(path)


def p12(sequences) -> np.ndarray:
    codes = np.array([["ACGU".index(s[p-1]) for p in POSITIONS] for s in sequences], dtype=np.int8)
    return np.eye(4, dtype=float)[codes].reshape(len(codes), 48)


def views(token_representation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (token_representation[:, POSITIONS].reshape(len(token_representation), 7680),
            np.concatenate((token_representation[:, 115:120].mean(axis=1),
                            token_representation[:, 133:140].mean(axis=1)), axis=1))


def score(y, prediction) -> float:
    if np.ptp(y) == 0 or np.ptp(prediction) == 0:
        return 0.0
    return float(pearsonr(rankdata(y), rankdata(prediction))[0])


def metrics(y, prediction, indices, energy=True) -> dict:
    truth_order = np.lexsort((indices, np.round(y, 12)))
    pred_order = np.lexsort((indices, np.round(prediction, 12)))
    k = int(np.ceil(len(y)/10))
    result = {"spearman": score(y, prediction),
              "top10_recall": len(set(truth_order[:k]) & set(pred_order[:k]))/k,
              "best10_regret": float(np.min(y[pred_order[:10]])-np.min(y))}
    if energy:
        result.update(mae=float(np.mean(abs(y-prediction))), rmse=float(np.sqrt(np.mean((y-prediction)**2))))
    return result


def outer_split(sequences, seed, phase):
    ix = np.arange(len(sequences))
    if phase == "random":
        return train_test_split(ix, test_size=.2, random_state=seed)
    groups = np.array([s[114:119] for s in sequences])
    return next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(ix, groups=groups))


def inner_splits(sequences, train, seed, phase):
    if phase == "random":
        pairs = KFold(3, shuffle=True, random_state=seed+400000).split(train)
    else:
        groups = np.array([s[114:119] for s in sequences])[train]
        pairs = GroupKFold(3).split(train, groups=groups)
    return [(train[a], train[b]) for a,b in pairs]


def fit_transform(raw, train, target, embedding, random_state):
    started = time.perf_counter()
    current = np.asarray(raw[train], dtype=float)
    active = np.flatnonzero(np.ptp(current, axis=0)>1e-12)
    if not len(active) or (embedding and min(len(active),len(train))<64):
        raise ValueError("insufficient_active_dimensions")
    scale = StandardScaler().fit(current[:, active])
    xtrain = scale.transform(current[:, active])
    xtarget = scale.transform(np.asarray(raw[target][:, active], dtype=float))
    state = {"train_indices": train.tolist(), "active": active, "mean": scale.mean_, "scale": scale.scale_}
    if embedding:
        pca = PCA(n_components=64, svd_solver="randomized", n_oversamples=10,
                  iterated_power=4, power_iteration_normalizer="QR", whiten=False,
                  random_state=random_state).fit(xtrain)
        xtrain, xtarget = pca.transform(xtrain), pca.transform(xtarget)
        pcscale = StandardScaler().fit(xtrain)
        xtrain, xtarget = pcscale.transform(xtrain), pcscale.transform(xtarget)
        state.update(pca_mean=pca.mean_, components=pca.components_, pc_mean=pcscale.mean_,
                     pc_scale=pcscale.scale_, explained_variance=pca.explained_variance_,
                     pca_random_state=random_state)
    dimension = xtrain.shape[1]
    state["dimension"] = dimension
    xtrain, xtarget = xtrain/np.sqrt(dimension), xtarget/np.sqrt(dimension)
    if not np.isfinite(xtrain).all() or not np.isfinite(xtarget).all():
        raise ValueError("nonfinite_transformed_features")
    return xtrain, xtarget, state, time.perf_counter()-started


def transform(raw, state):
    x = (np.asarray(raw[:, state["active"]], dtype=float)-state["mean"])/state["scale"]
    if "components" in state:
        x = (x-state["pca_mean"]) @ state["components"].T
        x = (x-state["pc_mean"])/state["pc_scale"]
    return x/np.sqrt(state["dimension"])


def fit_ridge(xtrain, ytrain, lam):
    started = time.perf_counter()
    model = Ridge(solver="svd", fit_intercept=True, alpha=len(ytrain)*lam).fit(xtrain, ytrain)
    state = {"coef": model.coef_, "intercept": float(model.intercept_), "lambda": lam,
             "alpha": len(ytrain)*lam, "training_rows": len(ytrain)}
    return state, time.perf_counter()-started


def predict(x, state):
    return x @ state["coef"]+state["intercept"]


def choose(grid):
    if any(any(fold["status"]!="PASS" for fold in setting["folds"]) for setting in grid):
        return None
    best = 0
    for index in range(1,len(grid)):
        if grid[index]["mean_spearman"]>grid[best]["mean_spearman"]+1e-12:
            best=index
    return best


def select_heads(raw_blocks, y, folds, seed, arm_ids):
    grids = {arm:[{"setting_index":i,"lambda":lam,"folds":[]} for i,lam in enumerate(LAMBDA)] for arm in arm_ids}
    transform_cost = {arm:0.0 for arm in arm_ids}
    physical_seconds = 0.0
    transform_records=[]
    for fold_index,(train,valid) in enumerate(folds):
        transformed, block_seconds, block_errors = {},{},{}
        needed = set(block for arm in arm_ids for block in ARMS[arm])
        fold_details={}
        for block in ("P12",)+BLOCKS:
            if block not in needed:
                continue
            started=time.perf_counter()
            try:
                a,b,state,seconds=fit_transform(raw_blocks[block],train,valid,block!="P12",seed+500000+fold_index)
                transformed[block]=(a,b)
                fold_details[block]={"status":"PASS","training_indices":state["train_indices"],
                                     "active_columns":state["active"].tolist(),"output_dimension":state["dimension"],
                                     "pca_random_state":state.get("pca_random_state")}
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
                seconds=time.perf_counter()-started
                block_errors[block]=str(error)
                fold_details[block]={"status":"FAILED","reason":str(error),"training_indices":train.tolist()}
            block_seconds[block]=seconds
            physical_seconds+=seconds
        transform_records.append(fold_details)
        for arm in arm_ids:
            parts=ARMS[arm]
            transform_cost[arm]+=sum(block_seconds[block] for block in parts)
            if not any(block in block_errors for block in parts):
                xtrain=np.concatenate([transformed[b][0] for b in parts],axis=1)
                xvalid=np.concatenate([transformed[b][1] for b in parts],axis=1)
            for setting in grids[arm]:
                started=time.perf_counter()
                try:
                    if any(block in block_errors for block in parts):
                        raise ValueError("training_transform_failed")
                    state,fit_seconds=fit_ridge(xtrain,y[train],setting["lambda"])
                    pred_started=time.perf_counter()
                    prediction=predict(xvalid,state)
                    pred_seconds=time.perf_counter()-pred_started
                    if not np.isfinite(prediction).all():
                        raise ValueError("nonfinite_inner_prediction")
                    record={"status":"PASS","spearman":score(y[valid],prediction),
                            "validation_prediction":prediction.tolist(),"fit_seconds":fit_seconds,
                            "prediction_seconds":pred_seconds,"alpha":state["alpha"],"training_rows":len(train)}
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
                    record={"status":"FAILED","reason":str(error),"fit_seconds":time.perf_counter()-started,"prediction_seconds":0.0}
                setting["folds"].append(record)
    result={}
    for arm,grid in grids.items():
        for setting in grid:
            setting["mean_spearman"] = float(np.mean([r["spearman"] for r in setting["folds"]])) if all(r["status"]=="PASS" for r in setting["folds"]) else None
        selected=choose(grid)
        result[arm]={"status":"PASS" if selected is not None else "FAILED","grid":grid,
                     "chosen_index":selected,"inner_transform_seconds":transform_cost[arm],
                     "inner_head_seconds":sum(r["fit_seconds"]+r["prediction_seconds"] for setting in grid for r in setting["folds"])}
    return result, {"physical_inner_transform_seconds":physical_seconds,"transforms":transform_records}
