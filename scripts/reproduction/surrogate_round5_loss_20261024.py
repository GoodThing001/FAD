"""Frozen P12 XGB loss comparison with paired outer splits."""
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
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts.reproduction.feature_round3_group_20261024 import (
    atomic_csv, atomic_json, blocks_from_sequences, outer_split)
from scripts.reproduction.refresh_benchmark_20261021 import make_model, spearman
from scripts.reproduction.refresh_features_20261021 import POSITIONS

RECIPES = ("B01", "B", "B03", "B04", "L1", "L2", "F_EQ")
CONTROLS = ("B01", "B", "B03", "B04", "F_EQ")


def pseudo_huber_objective(delta: float):
    def objective(y_true: np.ndarray, y_pred: np.ndarray):
        residual = y_pred - y_true
        scale = np.sqrt(1.0 + np.square(residual / delta))
        return residual / scale, np.power(scale, -3.0)
    return objective


def score(truth: np.ndarray, prediction: np.ndarray, indices: np.ndarray,
          energy: bool) -> dict[str, float]:
    top = max(1, int(np.ceil(len(truth) * 0.1)))
    true_order = np.lexsort((indices, np.round(truth, 12)))
    pred_order = np.lexsort((indices, np.round(prediction, 12)))
    result = {"spearman": spearman(truth, prediction),
              "top10_recall": len(set(true_order[:top]) & set(pred_order[:top])) / top,
              "best10_regret": float(np.min(truth[pred_order[:10]]) - np.min(truth))}
    if energy:
        result.update(mae=float(np.abs(truth - prediction).mean()),
                      rmse=float(np.sqrt(np.mean(np.square(truth - prediction)))))
    return result


def fit_recipe(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
               recipe: str, seed: int, fixed_xgb: dict):
    start = time.perf_counter()
    varying = np.flatnonzero(np.ptp(x[train], axis=0) > 1e-10)
    assert len(varying)
    scaler = StandardScaler().fit(x[train][:, varying])
    x_train = scaler.transform(x[train][:, varying])
    x_test = scaler.transform(x[test][:, varying])
    prep_seconds = time.perf_counter() - start
    y_train = y[train]
    loss_details = {}
    if recipe in ("L1", "L2"):
        if recipe == "L1":
            delta = float(np.std(y_train, ddof=0))
            assert delta > 0
            model = XGBRegressor(**fixed_xgb, random_state=seed,
                                 objective=pseudo_huber_objective(delta))
            fit_args = {}
            loss_details = {"delta": delta}
        else:
            threshold = float(np.quantile(y_train, .2, method="linear"))
            raw = np.where(y_train <= threshold, 2.0, 1.0)
            weights = raw / raw.mean()
            model = XGBRegressor(**fixed_xgb, random_state=seed,
                                 objective="reg:squarederror")
            fit_args = {"sample_weight": weights}
            loss_details = {"weight_threshold": threshold,
                            "weight_normalizer": float(raw.mean()),
                            "high_weight_count": int(np.sum(y_train <= threshold))}
    else:
        model_name = {"B01": "RF", "B": "XGB", "B03": "CatBoost", "B04": "RF"}[recipe]
        model = make_model(model_name, seed)
        fit_args = {}
    start = time.perf_counter()
    model.fit(x_train, y_train, **fit_args)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = np.asarray(model.predict(x_test), dtype=float)
    predict_seconds = time.perf_counter() - start
    assert prediction.shape == (len(test),) and np.isfinite(prediction).all()
    return prediction, {"selected_feature_columns": len(varying),
                        "preprocess_seconds": prep_seconds,
                        "fit_seconds": fit_seconds,
                        "predict_seconds": predict_seconds, **loss_details}


def one_seed(seed: int, phase: str, frame: pd.DataFrame, blocks: dict,
             design_codes: np.ndarray, plan: dict, cells: Path,
             recipes: tuple[str, ...]) -> list[dict]:
    y = frame.gbsa.to_numpy(dtype=float)
    train, test, distance = outer_split(frame, seed, phase, design_codes)
    split = {"phase": phase, "train": train.tolist(), "test": test.tolist()}
    split_path = cells.parent / f"split_{seed}.json"
    if split_path.exists():
        assert json.loads(split_path.read_text(encoding="utf-8")) == split
    else:
        atomic_json(split_path, split)
    features = {"B01": blocks["P"], "B": blocks["P12"],
                "B03": np.concatenate([blocks["P"], blocks["E"]], axis=1),
                "B04": np.concatenate([blocks["P"], blocks["K"], blocks["E"]], axis=1),
                "L1": blocks["P12"], "L2": blocks["P12"]}
    rows = []
    predictions = {}
    for recipe in recipes:
        path = cells / f"{phase}_{seed}_{recipe}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            pred = pd.read_csv(cells / row["prediction_file"])
            assert pred.canonical_index.tolist() == test.tolist()
            predictions[recipe] = pred.prediction.to_numpy(dtype=float)
            rows.append(row)
            continue
        start = time.perf_counter()
        if recipe == "F_EQ":
            prediction = sum((rankdata(predictions[r]) for r in ("B", "B03", "B04"))) / (3 * len(test))
            member_rows = [next(row for row in rows if row["recipe_id"] == r)
                           for r in ("B", "B03", "B04")]
            cost = {"member_fit_seconds": sum(float(r["fit_seconds"]) for r in member_rows),
                    "member_preprocess_predict_seconds": sum(
                        float(r["preprocess_seconds"] + r["predict_seconds"])
                        for r in member_rows)}
            energy = False
        else:
            prediction, cost = fit_recipe(features[recipe], y, train, test,
                                          recipe, seed, plan["fixed_xgb"])
            energy = True
        predictions[recipe] = prediction
        filename = f"{phase}_{seed}_{recipe}.csv"
        atomic_csv(cells / filename, pd.DataFrame({
            "canonical_index": test, "candidate_id": frame.candidate_id.to_numpy()[test],
            "truth": y[test], "prediction": prediction,
            "min_train_hamming": distance}))
        row = {"seed": seed, "split": phase, "recipe_id": recipe,
               "score_unit": "gbsa" if energy else "normalized_rank",
               "n_train": len(train), "n_test": len(test),
               "feature_columns": features[recipe].shape[1] if energy else None,
               **cost, **score(y[test], prediction, test, energy),
               "total_seconds": time.perf_counter() - start,
               "prediction_file": filename}
        atomic_json(path, row)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--phase", choices=["random", "motif"], required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--candidate", choices=["L1", "L2"], default=None)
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
        args.smoke and args.phase == "random" and args.seed_start == 69999 and args.seeds == 1)
    assert args.candidate is None if args.seeds != 100 else args.candidate in ("L1", "L2")
    recipes = RECIPES if args.candidate is None else CONTROLS + (args.candidate,)
    frame = pd.read_csv(ROOT / args.data)
    assert len(frame) == 2004 and frame.Sequence.is_unique
    assert frame.Sequence.str.len().eq(149).all() and np.isfinite(frame.gbsa).all()
    reference = json.loads((ROOT / plan["reference"]).read_text(encoding="utf-8"))
    assert reference["mutation_positions_1based"] == POSITIONS
    blocks = blocks_from_sequences(frame.Sequence)
    codes = np.array([["ACGU".index(seq[p - 1]) for p in POSITIONS]
                      for seq in frame.Sequence], dtype=np.uint8)
    cells = ROOT / args.log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    all_rows = []
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    for offset in range(0, len(seeds), args.workers):
        batch = Parallel(n_jobs=args.workers)(
            delayed(one_seed)(seed, args.phase, frame, blocks, codes, plan, cells, recipes)
            for seed in seeds[offset:offset + args.workers])
        all_rows.extend(row for group in batch for row in group)
        atomic_csv(ROOT / args.output, pd.DataFrame(all_rows))
        atomic_json(cells.parent / "progress.json",
                    {"phase": args.phase, "completed_seeds": offset + len(batch),
                     "rows": len(all_rows), "expected_rows": len(seeds) * len(recipes)})
        print(json.dumps({"phase": args.phase, "completed_seeds": offset + len(batch),
                          "rows": len(all_rows)}), flush=True)
    assert len(all_rows) == len(seeds) * len(recipes)


if __name__ == "__main__":
    main()
