"""Independent split, inner-selection, and prediction audit for round eight."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("G_GROUP", "K_FRAG", "F_LOW_RANK")
RECIPES = ("B_XGB", "B_CAT", "B_RF", "B_FUSION") + FAMILIES


def score(y: np.ndarray, p: np.ndarray) -> float:
    if np.ptp(y) == 0 or np.ptp(p) == 0:
        return 0.0
    return float(pearsonr(rankdata(y), rankdata(p))[0])


def metrics(y: np.ndarray, p: np.ndarray, index: np.ndarray, energy: bool) -> dict:
    truth_order = np.lexsort((index, np.round(y, 12)))
    pred_order = np.lexsort((index, np.round(p, 12)))
    k = max(1, int(np.ceil(len(y) * .1)))
    result = {"spearman": score(y, p),
              "top10_recall": len(set(truth_order[:k]) & set(pred_order[:k])) / k,
              "best10_regret": float(np.min(y[pred_order[:10]]) - np.min(y))}
    if energy:
        result["mae"] = float(np.mean(abs(y-p)))
        result["rmse"] = float(np.sqrt(np.mean((y-p)**2)))
    return result


def outer(frame: pd.DataFrame, seed: int, phase: str) -> tuple[np.ndarray, np.ndarray]:
    ix = np.arange(len(frame))
    if phase == "random":
        return train_test_split(ix, test_size=.2, random_state=seed)
    groups = frame.Sequence.str[114:119].to_numpy()
    return next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(ix, groups=groups))


def inner(frame: pd.DataFrame, train: np.ndarray, seed: int, phase: str) -> list[tuple[np.ndarray, np.ndarray]]:
    if phase == "random":
        pairs = KFold(n_splits=3, shuffle=True, random_state=seed+400000).split(train)
    else:
        pairs = GroupKFold(n_splits=3).split(train, groups=frame.Sequence.str[114:119].to_numpy()[train])
    return [(train[a], train[b]) for a, b in pairs]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(a: float, b: float, label: str) -> None:
    require(np.isclose(a, b, rtol=1e-8, atol=1e-8), f"{label}: {a} != {b}")


def audit(run_id: str) -> dict:
    run = ROOT / "evidence/spearman_round8_20261024/runs" / run_id
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    args = config["arguments"]
    phase, start, count = args["phase"], args["seed-start"], args["seeds"]
    plan = json.loads((ROOT / args["plan"]).read_text(encoding="utf-8"))
    frame = pd.read_csv(ROOT / args["data"])
    require(len(frame) == 2004 and frame.Sequence.is_unique, "dataset identity")
    require((frame.Sequence.str.len() == 149).all(), "sequence lengths")
    require((run / "DONE").exists(), "run not DONE")
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    require(bool(manifest.get("environment")), "run environment/manifest")
    require(manifest["canonical_data"]["registry_match"] is True and
            manifest["canonical_data"]["dataset_id"] == plan["dataset_id"], "dataset registry")
    summary = pd.read_csv(run / "metrics.csv")
    expected_recipes = RECIPES if start != 92001 else RECIPES[:4] + tuple(args["families"].split(","))
    require(len(summary) == count * len(expected_recipes), "summary row count")
    require(set(summary.status) == {"PASS"}, "failed or missing cell")
    cells = run / "checkpoints/cells"
    y = frame.gbsa.to_numpy(dtype=float)
    codes = np.array([["ACGU".index(s[p-1]) for p in plan["input_positions_1_based"]]
                      for s in frame.Sequence], dtype=np.uint8)
    checked_inner = 0
    checked_outer = 0
    for seed in range(start, start+count):
        train, test = outer(frame, seed, phase)
        split = json.loads((run / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
        require(split["seed"] == seed and split["phase"] == phase, "split header")
        require(split["train"] == train.tolist() and split["test"] == test.tolist(), f"outer split {seed}")
        distance = np.rint(cdist(codes[test], codes[train], metric="hamming").min(axis=1)*12).astype(int)
        predictions = {}
        shared_motif_folds = None
        for recipe in expected_recipes:
            row = json.loads((cells / f"{phase}_{seed}_{recipe}.json").read_text(encoding="utf-8"))
            require(row["seed"] == seed and row["phase"] == phase and row["recipe_id"] == recipe and row["status"] == "PASS", f"cell {seed} {recipe}")
            summary_row = summary[(summary.seed == seed) & (summary.recipe_id == recipe)]
            require(len(summary_row) == 1, f"summary key {seed} {recipe}")
            for key in ("spearman", "top10_recall", "best10_regret", "total_seconds"):
                close(float(summary_row.iloc[0][key]), float(row[key]), f"summary {key}")
            pred = pd.read_csv(cells / row["prediction_file"])
            require(len(pred) == len(test) and pred.canonical_index.tolist() == test.tolist(), f"prediction index {seed} {recipe}")
            require(pred.candidate_id.tolist() == frame.candidate_id.iloc[test].tolist(), f"candidate IDs {seed} {recipe}")
            require(np.allclose(pred.truth, y[test], rtol=0, atol=1e-10), f"truth {seed} {recipe}")
            require(pred.min_train_hamming.tolist() == distance.tolist(), f"distance {seed} {recipe}")
            p = pred.prediction.to_numpy(dtype=float)
            require(np.isfinite(p).all(), f"nonfinite prediction {seed} {recipe}")
            metric_prediction = p
            if recipe == "B_FUSION":
                metric_prediction = sum(rankdata(predictions[key])/len(test)
                                        for key in ("B_XGB", "B_CAT", "B_RF"))/3
                require(np.allclose(p, metric_prediction, rtol=0, atol=1e-12), f"fusion values {seed}")
            for key, value in metrics(y[test], metric_prediction, test, recipe != "B_FUSION").items():
                close(row[key], value, f"metric {seed} {recipe} {key}")
            require(np.isfinite(row["total_seconds"]) and row["total_seconds"] >= 0, "cost")
            predictions[recipe] = p
            checked_outer += 1
            if recipe not in FAMILIES:
                continue
            selection = json.loads((cells / row["selection_file"]).read_text(encoding="utf-8"))
            require(selection["status"] == "PASS" and selection["outer_train"] == train.tolist(), f"selection {seed} {recipe}")
            require(len(selection["inner_folds"]) == 3, "inner fold count")
            if phase == "random":
                folds = inner(frame, train, seed, phase)
            else:
                folds = [(np.asarray(item["train"]), np.asarray(item["validation"]))
                         for item in selection["inner_folds"]]
                require(sum(len(valid) for _, valid in folds) == len(train) and
                        len(set(np.concatenate([valid for _, valid in folds]))) == len(train),
                        f"inner validation coverage {seed}")
                motif_groups = frame.Sequence.str[114:119].to_numpy()
                for inner_train, valid in folds:
                    require(len(valid)>0 and len(inner_train)>0 and
                            set(inner_train).isdisjoint(valid) and
                            set(inner_train) | set(valid) == set(train) and
                            set(motif_groups[inner_train]).isdisjoint(motif_groups[valid]),
                            f"motif inner grouping {seed} {recipe}")
                if shared_motif_folds is None:
                    shared_motif_folds = [valid.tolist() for _, valid in folds]
                else:
                    require(shared_motif_folds == [valid.tolist() for _, valid in folds],
                            f"inner folds not shared {seed}")
            for saved, (inner_train, valid) in zip(selection["inner_folds"], folds):
                require(saved["train"] == inner_train.tolist() and saved["validation"] == valid.tolist(), f"inner split {seed} {recipe}")
            grid = selection["grid"]
            require(len(grid) == plan["families"][recipe]["candidate_count"], f"grid size {seed} {recipe}")
            spec = plan["families"][recipe]
            if recipe == "G_GROUP":
                frozen_grid = [{"ratio": ratio, "q": q} for ratio in spec["lambda_ratio_to_training_lambda_max"]
                               for q in spec["pair_penalty_multiplier"]]
            elif recipe == "K_FRAG":
                frozen_grid = [{"combination": combination, "gamma": gamma, "ridge_lambda": lam}
                               for combination in spec["kernel_combinations"] for gamma in spec["gamma"]
                               for lam in spec["ridge_lambda"]]
            else:
                frozen_grid = [{"rank": rank, "l2": lam} for rank in spec["rank"] for lam in spec["l2_weight"]]
            means = []
            for setting_index, setting in enumerate(grid):
                require(setting["setting_index"] == setting_index and len(setting["folds"]) == 3, "setting order/fold count")
                require(setting["setting"] == frozen_grid[setting_index], "frozen setting")
                values = []
                for fold_index, (record, (_, valid)) in enumerate(zip(setting["folds"], folds)):
                    require(record["status"] == "PASS", f"failed frozen setting {seed} {recipe}")
                    require(record["fit_seed"] == seed*1000+setting_index*10+fold_index, "fit seed")
                    inner_p = np.asarray(record["validation_prediction"], dtype=float)
                    require(len(inner_p) == len(valid) and np.isfinite(inner_p).all(), "inner prediction")
                    value = score(y[valid], inner_p)
                    close(record["spearman"], value, f"inner score {seed} {recipe}")
                    if recipe == "G_GROUP":
                        require(record["detail"]["converged"], "group nonconverged")
                    values.append(value)
                    checked_inner += 1
                close(setting["mean_spearman"], np.mean(values), "inner mean")
                means.append(np.mean(values))
            best = 0
            for index in range(1, len(means)):
                if means[index] > means[best]+1e-12:
                    best = index
            require(selection["chosen_index"] == best and row["chosen_index"] == best, f"chosen setting {seed} {recipe}")
        fusion = sum(rankdata(predictions[key])/len(test) for key in ("B_XGB", "B_CAT", "B_RF"))/3
        require(np.allclose(predictions["B_FUSION"], fusion, rtol=0, atol=1e-12), f"fusion {seed}")
    return {"run_id": run_id, "status": "PASS", "phase": phase, "seeds": count,
            "outer_prediction_cells": checked_outer, "inner_prediction_cells": checked_inner,
            "fusion_metric_source": "reconstructed exact rank average from the three member prediction files; saved fusion CSV is checked within 1e-12",
            "selection_rule": "all settings successful; first inner-mean maximum at tolerance 1e-12"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    args = parser.parse_args()
    output = audit(args.run_id)
    destination = ROOT / "reports/spearman_round8_20261024" / f"{args.run_id}_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
