"""Paired outer-split benchmark of three frozen sequence interaction families."""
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
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from scripts.reproduction.refresh_benchmark_20261021 import make_model
from scripts.reproduction.refresh_features_20261021 import POSITIONS, sequence_blocks
from scripts.reproduction.spearman_round8_models_20261025 import (
    design_codes, fm_predict, group_features, kernel_predict, predict_group,
    prepare_group, solve_group,
)


BASELINES = ("B_XGB", "B_CAT", "B_RF", "B_FUSION")
ALL_FAMILIES = ("G_GROUP", "K_FRAG", "F_LOW_RANK")


def save_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def spearman(truth: np.ndarray, prediction: np.ndarray) -> float:
    if np.ptp(truth) == 0 or np.ptp(prediction) == 0:
        return 0.0
    return float(pearsonr(rankdata(truth), rankdata(prediction))[0])


def decision_metrics(truth: np.ndarray, prediction: np.ndarray,
                     canonical_index: np.ndarray, energy: bool) -> dict:
    true_order = np.lexsort((canonical_index, np.round(truth, 12)))
    pred_order = np.lexsort((canonical_index, np.round(prediction, 12)))
    top = max(1, int(np.ceil(0.1 * len(truth))))
    out = {"spearman": spearman(truth, prediction),
           "top10_recall": len(set(true_order[:top]) & set(pred_order[:top])) / top,
           "best10_regret": float(np.min(truth[pred_order[:10]]) - np.min(truth))}
    if energy:
        out["mae"] = float(np.mean(np.abs(truth - prediction)))
        out["rmse"] = float(np.sqrt(np.mean((truth - prediction)**2)))
    return out


def outer_split(frame: pd.DataFrame, seed: int, phase: str) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(frame))
    if phase == "random":
        train, test = train_test_split(indices, test_size=0.2, random_state=seed)
    elif phase == "motif":
        groups = frame.Sequence.str[114:119].to_numpy()
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                              random_state=seed).split(indices, groups=groups))
        assert not set(groups[train]) & set(groups[test])
    else:
        raise ValueError(phase)
    return np.asarray(train), np.asarray(test)


def inner_folds(frame: pd.DataFrame, train: np.ndarray, seed: int,
                phase: str) -> list[tuple[np.ndarray, np.ndarray]]:
    if phase == "random":
        generator = KFold(n_splits=3, shuffle=True, random_state=seed + 400000)
        pairs = generator.split(train)
    else:
        groups = frame.Sequence.str[114:119].to_numpy()[train]
        generator = GroupKFold(n_splits=3)
        pairs = generator.split(train, groups=groups)
    folds = [(train[a], train[b]) for a, b in pairs]
    if phase == "motif":
        group = frame.Sequence.str[114:119].to_numpy()
        assert all(not set(group[a]) & set(group[b]) for a, b in folds)
    return folds


def family_grid(plan: dict, family: str) -> list[dict]:
    spec = plan["families"][family]
    if family == "G_GROUP":
        return [{"ratio": ratio, "q": q}
                for ratio in spec["lambda_ratio_to_training_lambda_max"]
                for q in spec["pair_penalty_multiplier"]]
    if family == "K_FRAG":
        return [{"combination": combination, "gamma": gamma, "ridge_lambda": lam}
                for combination in spec["kernel_combinations"]
                for gamma in spec["gamma"] for lam in spec["ridge_lambda"]]
    if family == "F_LOW_RANK":
        return [{"rank": rank, "l2": lam}
                for rank in spec["rank"] for lam in spec["l2_weight"]]
    raise ValueError(family)


def _family_fit(family: str, setting: dict, features: np.ndarray,
                groups: list[np.ndarray] | None, y: np.ndarray,
                train: np.ndarray, target: np.ndarray, fit_seed: int) -> tuple[np.ndarray, dict]:
    if family == "G_GROUP":
        problem = prepare_group(features, groups, y, train)
        beta, detail = solve_group(problem, setting["ratio"], setting["q"])
        if not detail["converged"]:
            raise RuntimeError("group_solver_nonconverged")
        started = time.perf_counter()
        prediction = predict_group(problem, beta, features, target)
        detail["prediction_seconds"] = time.perf_counter() - started
        return prediction, detail
    if family == "K_FRAG":
        prediction, seconds = kernel_predict(features, y, train, target,
                                    setting["gamma"], setting["combination"],
                                    setting["ridge_lambda"], return_timing=True)
        return prediction, {"prediction_seconds": seconds}
    if family == "F_LOW_RANK":
        prediction, seconds = fm_predict(features, y, train, target, setting["rank"],
                                         setting["l2"], fit_seed, return_timing=True)
        return prediction, {"prediction_seconds": seconds}
    raise ValueError(family)


def select_family(frame: pd.DataFrame, features: np.ndarray,
                  groups: list[np.ndarray] | None, y: np.ndarray,
                  outer_train: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
                  family: str, plan: dict, seed: int) -> dict:
    grid = family_grid(plan, family)
    assert len(grid) == plan["families"][family]["candidate_count"]
    records = []
    for index, setting in enumerate(grid):
        fold_records = []
        for fold_index, (train, valid) in enumerate(folds):
            started = time.perf_counter()
            try:
                prediction, detail = _family_fit(
                    family, setting, features, groups, y, train, valid,
                    seed * 1000 + index * 10 + fold_index)
                if not np.isfinite(prediction).all():
                    raise ValueError("nonfinite_prediction")
                record = {"status": "PASS", "spearman": spearman(y[valid], prediction),
                          "validation_prediction": prediction.tolist(),
                          "fit_seed": seed * 1000 + index * 10 + fold_index,
                          "fit_predict_seconds": time.perf_counter() - started,
                          "detail": detail}
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                record = {"status": "FAILED", "reason": str(error),
                          "fit_predict_seconds": time.perf_counter() - started}
            fold_records.append(record)
        records.append({"setting_index": index, "setting": setting,
                        "folds": fold_records,
                        "mean_spearman": float(np.mean([r["spearman"] for r in fold_records]))
                        if all(r["status"] == "PASS" for r in fold_records) else None})
    if any(record["mean_spearman"] is None for record in records):
        return {"status": "FAILED", "family": family, "grid": records,
                "reason": "at_least_one_frozen_setting_failed",
                "inner_folds": [{"train": train.tolist(), "validation": valid.tolist()}
                                for train, valid in folds],
                "outer_train": outer_train.tolist()}
    best = 0
    for index in range(1, len(records)):
        if records[index]["mean_spearman"] > records[best]["mean_spearman"] + 1e-12:
            best = index
    return {"status": "PASS", "family": family, "grid": records,
            "chosen_index": best, "chosen_setting": grid[best],
            "inner_folds": [{"train": train.tolist(), "validation": valid.tolist()}
                            for train, valid in folds],
            "outer_train": outer_train.tolist()}


def fit_baseline(x: np.ndarray, y: np.ndarray, train: np.ndarray,
                 test: np.ndarray, model_name: str, seed: int) -> tuple[np.ndarray, dict]:
    start = time.perf_counter()
    active = np.flatnonzero(np.ptp(x[train], axis=0) > 1e-10)
    scaler = StandardScaler().fit(x[train][:, active])
    train_x = scaler.transform(x[train][:, active])
    test_x = scaler.transform(x[test][:, active])
    preparation = time.perf_counter() - start
    model = make_model(model_name, seed)
    start = time.perf_counter()
    model.fit(train_x, y[train])
    fit = time.perf_counter() - start
    start = time.perf_counter()
    prediction = np.asarray(model.predict(test_x), dtype=np.float64)
    inference = time.perf_counter() - start
    return prediction, {"preparation_seconds": preparation,
                        "fit_seconds": fit, "prediction_seconds": inference,
                        "selected_columns": len(active)}


def prediction_frame(frame: pd.DataFrame, y: np.ndarray, test: np.ndarray,
                     distance: np.ndarray, prediction: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"canonical_index": test,
                         "candidate_id": frame.candidate_id.to_numpy()[test],
                         "truth": y[test], "prediction": prediction,
                         "min_train_hamming": distance})


def one_seed(seed: int, phase: str, frame: pd.DataFrame, plan: dict,
             cells: Path, families: tuple[str, ...]) -> list[dict]:
    y = frame.gbsa.to_numpy(dtype=np.float64)
    train, test = outer_split(frame, seed, phase)
    split = {"seed": seed, "phase": phase, "train": train.tolist(), "test": test.tolist()}
    split_path = cells.parent / f"split_{seed}.json"
    if split_path.exists():
        assert json.loads(split_path.read_text(encoding="utf-8")) == split
    else:
        save_json(split_path, split)
    codes = design_codes(frame.Sequence)
    distance = np.rint(cdist(codes[test], codes[train], metric="hamming").min(axis=1) * 12).astype(int)
    predictions = {}
    rows = []
    baseline_start = time.perf_counter()
    blocks, _ = sequence_blocks(frame.Sequence)
    p12 = blocks["P"].reshape(len(frame), 149, 4)[:,
                               np.asarray(POSITIONS) - 1, :].reshape(len(frame), 48)
    baseline_features = {
        "B_XGB": (p12, "XGB"),
        "B_CAT": (np.concatenate((blocks["P"], blocks["E"]), axis=1), "CatBoost"),
        "B_RF": (np.concatenate((blocks["P"], blocks["K"], blocks["E"]), axis=1), "RF"),
    }
    feature_construction = time.perf_counter() - baseline_start
    for recipe in BASELINES[:3]:
        path = cells / f"{phase}_{seed}_{recipe}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            predictions[recipe] = pd.read_csv(cells / row["prediction_file"]).prediction.to_numpy()
            rows.append(row)
            continue
        x, model_name = baseline_features[recipe]
        prediction, cost = fit_baseline(x, y, train, test, model_name, seed)
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite baseline prediction")
        filename = f"{phase}_{seed}_{recipe}.csv"
        save_csv(cells / filename, prediction_frame(frame, y, test, distance, prediction))
        row = {"seed": seed, "phase": phase, "recipe_id": recipe, "status": "PASS",
               "n_train": len(train), "n_test": len(test), "prediction_file": filename,
               "score_unit": "gbsa", **cost,
               "total_seconds": sum(cost[k] for k in ("preparation_seconds", "fit_seconds", "prediction_seconds")),
               **decision_metrics(y[test], prediction, test, True)}
        save_json(path, row)
        predictions[recipe] = prediction
        rows.append(row)
    fusion_path = cells / f"{phase}_{seed}_B_FUSION.json"
    if fusion_path.exists():
        row = json.loads(fusion_path.read_text(encoding="utf-8"))
    else:
        start = time.perf_counter()
        fusion = sum(rankdata(predictions[key]) / len(test)
                     for key in BASELINES[:3]) / 3.0
        rank_seconds = time.perf_counter() - start
        filename = f"{phase}_{seed}_B_FUSION.csv"
        save_csv(cells / filename, prediction_frame(frame, y, test, distance, fusion))
        member_total = sum(float(r["total_seconds"]) for r in rows)
        row = {"seed": seed, "phase": phase, "recipe_id": "B_FUSION", "status": "PASS",
               "n_train": len(train), "n_test": len(test), "prediction_file": filename,
               "score_unit": "normalized_rank", "feature_seconds": feature_construction,
               "member_seconds": member_total, "rank_seconds": rank_seconds,
               "total_seconds": feature_construction + member_total + rank_seconds,
               **decision_metrics(y[test], fusion, test, False)}
        save_json(fusion_path, row)
    rows.append(row)
    folds = inner_folds(frame, train, seed, phase)
    for family in families:
        path = cells / f"{phase}_{seed}_{family}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        started = time.perf_counter()
        if family == "G_GROUP":
            features, groups = group_features(codes)
        elif family == "K_FRAG":
            features, groups = codes, None
        else:
            features, groups = np.eye(4, dtype=np.float64)[codes].reshape(len(frame), 48), None
        feature_seconds = time.perf_counter() - started
        start = time.perf_counter()
        selected = select_family(frame, features, groups, y, train, folds, family, plan, seed)
        search_seconds = time.perf_counter() - start
        selection_file = f"{phase}_{seed}_{family}_selection.json"
        save_json(cells / selection_file, selected)
        if selected["status"] == "FAILED":
            row = {"seed": seed, "phase": phase, "recipe_id": family, "status": "FAILED",
                   "reason": selected["reason"], "selection_file": selection_file,
                   "feature_seconds": feature_seconds, "inner_search_seconds": search_seconds,
                   "total_seconds": feature_seconds + search_seconds}
        else:
            start = time.perf_counter()
            try:
                prediction, detail = _family_fit(
                    family, selected["chosen_setting"], features, groups, y, train, test,
                    seed * 1000 + selected["chosen_index"] * 10 + 9)
                if not np.isfinite(prediction).all():
                    raise ValueError("nonfinite_outer_prediction")
                final_fit_predict_seconds = time.perf_counter() - start
                filename = f"{phase}_{seed}_{family}.csv"
                save_csv(cells / filename, prediction_frame(frame, y, test, distance, prediction))
                row = {"seed": seed, "phase": phase, "recipe_id": family, "status": "PASS",
                       "score_unit": "gbsa", "n_train": len(train), "n_test": len(test),
                       "prediction_file": filename, "selection_file": selection_file,
                       "chosen_index": selected["chosen_index"], "final_fit_detail": detail,
                       "prediction_seconds": detail["prediction_seconds"],
                       "feature_seconds": feature_seconds,
                       "inner_search_seconds": search_seconds,
                       "final_fit_predict_seconds": final_fit_predict_seconds,
                       "total_seconds": feature_seconds + search_seconds + final_fit_predict_seconds,
                       **decision_metrics(y[test], prediction, test, True)}
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                row = {"seed": seed, "phase": phase, "recipe_id": family, "status": "FAILED",
                       "reason": str(error), "selection_file": selection_file,
                       "feature_seconds": feature_seconds, "inner_search_seconds": search_seconds,
                       "total_seconds": feature_seconds + search_seconds + time.perf_counter() - start}
        save_json(path, row)
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--phase", choices=("random", "motif"), required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--families", default=",".join(ALL_FAMILIES))
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    families = tuple(args.families.split(","))
    if not set(families).issubset(ALL_FAMILIES) or not families:
        raise ValueError("unknown or empty family selection")
    expected = plan["splits"]["development_motif" if args.phase == "motif" else
                              "conditional_confirmation_random" if args.seed_start == 92001 else
                              "development_random"]
    if not args.smoke and (args.seed_start != expected["start"] or args.seeds != expected["count"]):
        raise ValueError("formal seed range differs from frozen plan")
    if not args.smoke and args.seed_start != 92001 and families != ALL_FAMILIES:
        raise ValueError("development must evaluate every frozen family")
    if not args.smoke and args.seed_start == 92001 and len(families) != 1:
        raise ValueError("confirmation requires exactly one promoted family")
    if args.workers > plan["budget"]["training_workers_max"]:
        raise ValueError("training worker budget exceeded")
    frame = pd.read_csv(ROOT / args.data)
    if len(frame) != 2004 or not frame.Sequence.is_unique or not (frame.Sequence.str.len() == 149).all():
        raise ValueError("active data contract failed")
    log_dir = ROOT / args.log_dir
    cells = log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    all_rows = []
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    for position in range(0, len(seeds), args.workers):
        chunk = seeds[position:position + args.workers]
        finished = Parallel(n_jobs=args.workers)(
            delayed(one_seed)(seed, args.phase, frame, plan, cells, families) for seed in chunk)
        all_rows.extend(row for group in finished for row in group)
        save_csv(ROOT / args.output, pd.DataFrame(all_rows))
        save_json(log_dir / "progress.json", {
            "phase": args.phase, "completed_seeds": len(all_rows) // (len(BASELINES) + len(families)),
            "rows": len(all_rows), "expected_rows": len(seeds) * (len(BASELINES) + len(families)),
            "failed_rows": sum(row["status"] != "PASS" for row in all_rows)})
        print(json.dumps({"phase": args.phase, "rows": len(all_rows),
                          "failed": sum(row["status"] != "PASS" for row in all_rows)}), flush=True)
    if any(row["status"] != "PASS" for row in all_rows):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
