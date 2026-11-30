"""Nested, fixed-budget XGB/P12 comparison on the active FMN table."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts.reproduction.feature_round3_group_20261024 import (
    atomic_csv, atomic_json, blocks_from_sequences, outer_split)
from scripts.reproduction.refresh_benchmark_20261021 import make_model, spearman
from scripts.reproduction.refresh_features_20261021 import POSITIONS


def order(scores: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.lexsort((indices, np.round(scores, 12)))


def score(truth: np.ndarray, prediction: np.ndarray, indices: np.ndarray,
          energy: bool) -> dict[str, float]:
    top = max(1, int(np.ceil(len(truth) * .1)))
    actual = order(truth, indices)[:top]
    ranked = order(prediction, indices)
    result = {"spearman": spearman(truth, prediction),
              "top10_recall": len(set(actual) & set(ranked[:top])) / top,
              "best10_regret": float(np.min(truth[ranked[:10]]) - np.min(truth))}
    if energy:
        result.update(mae=float(np.abs(truth - prediction).mean()),
                      rmse=float(np.sqrt(np.mean((truth - prediction) ** 2))))
    return result


def prepared(x: np.ndarray, train: np.ndarray, valid: np.ndarray):
    start = time.perf_counter()
    varying = np.flatnonzero(np.ptp(x[train], axis=0) > 1e-10)
    assert len(varying)
    scaler = StandardScaler().fit(x[train][:, varying])
    return (scaler.transform(x[train][:, varying]),
            scaler.transform(x[valid][:, varying]), len(varying),
            time.perf_counter() - start)


def fit_model(x: np.ndarray, y: np.ndarray, train: np.ndarray, valid: np.ndarray,
              model_name: str, seed: int, params: dict | None = None):
    x_train, x_valid, columns, prep_seconds = prepared(x, train, valid)
    if params is None:
        model = make_model(model_name, seed)
    else:
        model = XGBRegressor(**params, objective="reg:squarederror", n_jobs=1,
                             random_state=seed, tree_method="hist", device="cpu")
    start = time.perf_counter()
    model.fit(x_train, y[train])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = np.asarray(model.predict(x_valid), dtype=float)
    predict_seconds = time.perf_counter() - start
    assert prediction.shape == (len(valid),) and np.isfinite(prediction).all()
    return prediction, {"selected_feature_columns": columns,
                        "preprocess_seconds": prep_seconds,
                        "fit_seconds": fit_seconds,
                        "predict_seconds": predict_seconds}


def nested_search(frame: pd.DataFrame, x: np.ndarray, y: np.ndarray,
                  outer_train: np.ndarray, seed: int, phase: str, grid: list[dict]):
    start = time.perf_counter()
    local = np.arange(len(outer_train))
    if phase == "motif":
        groups = frame.Sequence.str[114:119].to_numpy()[outer_train]
        folds = list(GroupKFold(n_splits=3).split(local, groups=groups))
    else:
        folds = list(KFold(n_splits=3, shuffle=True,
                           random_state=seed + 400000).split(local))
    split_records = []
    for local_train, local_valid in folds:
        train, valid = outer_train[local_train], outer_train[local_valid]
        assert not set(train) & set(valid)
        if phase == "motif":
            groups_all = frame.Sequence.str[114:119].to_numpy()
            assert not set(groups_all[train]) & set(groups_all[valid])
        split_records.append({"train": train.tolist(), "valid": valid.tolist()})
    values = []
    for params in grid:
        candidate = []
        for fold in split_records:
            train = np.asarray(fold["train"], dtype=int)
            valid = np.asarray(fold["valid"], dtype=int)
            prediction, _ = fit_model(x, y, train, valid, "XGB", seed, params)
            candidate.append(spearman(y[valid], prediction))
        values.append(candidate)
    means = np.mean(values, axis=1)
    chosen = int(np.argmax(means))
    return {"seed": seed, "phase": phase, "outer_train": outer_train.tolist(),
            "inner_folds": split_records, "per_candidate_fold_spearman": values,
            "mean_inner_spearman": means.tolist(), "selected_grid_index": chosen,
            "search_seconds": time.perf_counter() - start,
            "inner_fit_count": len(grid) * 3}


def one_seed(seed: int, phase: str, frame: pd.DataFrame, blocks: dict,
             design_codes: np.ndarray, plan: dict, cells: Path) -> list[dict]:
    y = frame.gbsa.to_numpy(dtype=float)
    train, test, distance = outer_split(frame, seed, phase, design_codes)
    split_file = cells.parent / f"split_{seed}.json"
    split = {"phase": phase, "train": train.tolist(), "test": test.tolist()}
    if split_file.exists():
        assert json.loads(split_file.read_text(encoding="utf-8")) == split
    else:
        atomic_json(split_file, split)
    search_file = cells.parent / f"search_{seed}.json"
    if search_file.exists():
        search = json.loads(search_file.read_text(encoding="utf-8"))
        assert search["outer_train"] == train.tolist() and search["phase"] == phase
    else:
        search = nested_search(frame, blocks["P12"], y, train, seed, phase,
                               plan["xgb_grid"])
        atomic_json(search_file, search)

    features = {"B01": blocks["P"], "B02": blocks["P12"],
                "B03": np.concatenate([blocks["P"], blocks["E"]], axis=1),
                "B04": np.concatenate([blocks["P"], blocks["K"],
                                         blocks["E"]], axis=1),
                "T01": blocks["P12"]}
    models = {"B01": "RF", "B02": "XGB", "B03": "CatBoost",
              "B04": "RF", "T01": "XGB"}
    rows = []
    predictions = {}
    for recipe_id in ("B01", "B02", "B03", "B04", "T01"):
        path = cells / f"{phase}_{seed}_{recipe_id}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            p = pd.read_csv(cells / row["prediction_file"])
            assert p.canonical_index.tolist() == test.tolist()
            predictions[recipe_id] = p.prediction.to_numpy(dtype=float)
            rows.append(row)
            continue
        start = time.perf_counter()
        x = features[recipe_id]
        params = plan["xgb_grid"][search["selected_grid_index"]] if recipe_id == "T01" else None
        prediction, cost = fit_model(x, y, train, test, models[recipe_id], seed, params)
        predictions[recipe_id] = prediction
        filename = f"{phase}_{seed}_{recipe_id}.csv"
        atomic_csv(cells / filename, pd.DataFrame({
            "canonical_index": test,
            "candidate_id": frame.candidate_id.to_numpy()[test],
            "truth": y[test], "prediction": prediction,
            "min_train_hamming": distance}))
        row = {"seed": seed, "split": phase, "recipe_id": recipe_id,
               "score_unit": "gbsa", "model": models[recipe_id],
               "feature_columns": x.shape[1], "n_train": len(train), "n_test": len(test),
               "selected_grid_index": search["selected_grid_index"] if recipe_id == "T01" else -1,
               "inner_search_seconds": search["search_seconds"] if recipe_id == "T01" else 0.0,
               "inner_fit_count": search["inner_fit_count"] if recipe_id == "T01" else 0,
               **cost, **score(y[test], prediction, test, True),
               "total_seconds": time.perf_counter() - start +
               (search["search_seconds"] if recipe_id == "T01" else 0.0),
               "prediction_file": filename}
        atomic_json(path, row)
        rows.append(row)

    for recipe_id, members in (("F_EQ", ("B02", "B03", "B04")),
                               ("F_T", ("T01", "B03", "B04"))):
        path = cells / f"{phase}_{seed}_{recipe_id}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        start = time.perf_counter()
        prediction = np.mean([rankdata(predictions[r]) / len(test) for r in members], axis=0)
        filename = f"{phase}_{seed}_{recipe_id}.csv"
        atomic_csv(cells / filename, pd.DataFrame({
            "canonical_index": test,
            "candidate_id": frame.candidate_id.to_numpy()[test],
            "truth": y[test], "prediction": prediction,
            "min_train_hamming": distance}))
        members_rows = [next(row for row in rows if row["recipe_id"] == member)
                        for member in members]
        row = {"seed": seed, "split": phase, "recipe_id": recipe_id,
               "members": "+".join(members), "score_unit": "normalized_rank",
               "n_train": len(train), "n_test": len(test),
               "member_fit_seconds": sum(float(r["fit_seconds"]) for r in members_rows),
               "member_preprocess_predict_seconds": sum(
                   float(r["preprocess_seconds"] + r["predict_seconds"]) for r in members_rows),
               "inner_search_seconds": search["search_seconds"] if recipe_id == "F_T" else 0.0,
               "fusion_seconds": time.perf_counter() - start,
               **score(y[test], prediction, test, False),
               "prediction_file": filename}
        atomic_json(path, row)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--phase", choices=["random", "motif"], required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    assert args.data == plan["data"] and 1 <= args.workers <= plan["max_training_workers"]
    expected = (plan["seeds"]["development_motif"] if args.phase == "motif" else
                plan["seeds"]["conditional_confirmation_random"] if args.seeds == 100 else
                plan["seeds"]["development_random"])
    assert {"start": args.seed_start, "count": args.seeds} == expected or (
        args.smoke and args.phase == "random" and args.seed_start == 51001 and args.seeds == 1)
    assert len(plan["xgb_grid"]) <= 12 and plan["xgb_grid"][0] == plan["fixed_xgb"]
    frame = pd.read_csv(ROOT / args.data)
    assert len(frame) == 2004 and frame.Sequence.is_unique
    assert frame.Sequence.str.len().eq(149).all() and np.isfinite(frame.gbsa).all()
    reference = json.loads((ROOT / plan["reference"]).read_text(encoding="utf-8"))
    assert reference["mutation_positions_1based"] == POSITIONS
    blocks = blocks_from_sequences(frame.Sequence)
    codes = np.array([["ACGU".index(seq[position - 1]) for position in POSITIONS]
                      for seq in frame.Sequence], dtype=np.uint8)
    cells = ROOT / args.log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    all_rows = []
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    for offset in range(0, len(seeds), args.workers):
        batch = Parallel(n_jobs=args.workers)(
            delayed(one_seed)(seed, args.phase, frame, blocks, codes, plan, cells)
            for seed in seeds[offset:offset + args.workers])
        all_rows.extend(row for group in batch for row in group)
        atomic_csv(ROOT / args.output, pd.DataFrame(all_rows))
        atomic_json(cells.parent / "progress.json",
                    {"phase": args.phase, "completed_seeds": offset + len(batch),
                     "rows": len(all_rows), "expected_rows": len(seeds) * 7})
        print(json.dumps({"phase": args.phase, "completed_seeds": offset + len(batch),
                          "rows": len(all_rows)}), flush=True)
    assert len(all_rows) == len(seeds) * 7


if __name__ == "__main__":
    main()
