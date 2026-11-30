"""Independently check round-two splits, distances, predictions and decision metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import GroupShuffleSplit, train_test_split


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/feature_round2_20261024/runs"
OUT = ROOT / "reports/feature_round2_20261024"
KEYS = ("spearman", "mae", "rmse", "top10_recall", "best10_regret")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_input(relative: str) -> Path:
    return (ROOT / "evidence/refresh_20261021" / relative
            if relative.startswith("runs/refresh20261021_reference_features/")
            else ROOT / relative)


def measure(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    rank = 0.0 if np.std(prediction) == 0 or np.std(truth) == 0 else float(
        pearsonr(rankdata(truth), rankdata(prediction))[0])
    count = max(1, int(np.ceil(len(truth) * .1)))
    actual = set(np.argsort(truth)[:count])
    proposed = set(np.argsort(prediction)[:count])
    return {"spearman": rank, "mae": float(np.mean(np.abs(truth - prediction))),
            "rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
            "top10_recall": len(actual & proposed) / count,
            "best10_regret": float(np.min(truth[np.argsort(prediction)[:10]]) - np.min(truth))}


def audit(run_id: str) -> dict:
    run = EVIDENCE / run_id
    assert run_id.startswith("feature_round2_") and (run / "DONE").is_file()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    args = config["arguments"]
    plan_path = ROOT / args["plan"]
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frozen = json.loads(plan_path.with_name("FROZEN.json").read_text(encoding="utf-8"))
    assert sha(plan_path).upper() == frozen["plan_sha256"].upper()
    data_path = ROOT / args["data"]
    frame = pd.read_csv(data_path)
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    assert sha(data_path).upper() == active["sha256"].upper()
    registry = pd.read_csv(ROOT / "data/registry.csv")
    registered = registry.loc[registry.dataset_id.eq(active["dataset_id"]) &
                              registry.status.eq("canonical")]
    assert len(registered) == 1
    assert registered.iloc[0].source_path == args["data"]
    assert str(registered.iloc[0].sha256).upper() == active["sha256"].upper()
    assert manifest["canonical_data"]["sha256"].upper() == active["sha256"].upper()
    source_files = manifest["source_manifest"]["files"]
    for relative in ("scripts/reproduction/feature_round2_benchmark_20261024.py",
                     "scripts/reproduction/feature_round2_blocks_20261024.py"):
        assert source_files[relative] == sha(ROOT / relative)
    fingerprint = json.loads((run / "checkpoints/fingerprint.json").read_text(encoding="utf-8"))
    assert fingerprint["plan_sha256"] == sha(plan_path)
    assert fingerprint["data_sha256"] == sha(data_path)
    assert fingerprint["nupack_sha256"] == sha(local_input(plan["nupack"]))
    assert fingerprint["reference_features_sha256"] == sha(local_input(plan["reference_features"]))
    assert fingerprint["reference_validation_sha256"] == sha(local_input(plan["reference_validation"]))
    assert fingerprint["feature_source_sha256"] == sha(
        ROOT / "scripts/reproduction/feature_round2_blocks_20261024.py")
    assert fingerprint["training_source_sha256"] == sha(
        ROOT / "scripts/reproduction/feature_round2_benchmark_20261024.py")
    phase = args["phase"]
    seeds = list(range(int(args["seed-start"]), int(args["seed-start"]) + int(args["seeds"])))
    assert fingerprint["phase"] == phase and fingerprint["seeds"] == seeds
    recipes = plan["recipes"]
    if args.get("recipe-ids-file"):
        ids = json.loads((ROOT / args["recipe-ids-file"]).read_text(encoding="utf-8"))["recipe_ids"]
        recipes = [recipe for recipe in recipes if recipe["id"] in ids]
        assert len(recipes) == len(ids)
    recipe_by_id = {recipe["id"]: recipe for recipe in recipes}
    assert fingerprint["recipe_ids"] == list(recipe_by_id)
    metrics = pd.read_csv(run / "metrics.csv")
    assert len(metrics) == len(seeds) * len(recipes)
    assert len(metrics[["seed", "recipe_id"]].drop_duplicates()) == len(metrics)
    assert set(metrics.seed) == set(seeds) and set(metrics.recipe_id) == set(recipe_by_id)
    assert not metrics[list(KEYS)].isna().any().any()
    codes = np.array([["ACGU".index(sequence[position - 1])
                       for position in plan["feature_blocks"]["Nc"]["design_positions"]]
                      for sequence in frame.Sequence], dtype=np.uint8)
    checked = 0
    maximum_difference = {key: 0.0 for key in KEYS}
    distance_counts: dict[int, int] = {}
    for seed in seeds:
        if phase == "motif":
            groups = frame.Sequence.str[114:119].to_numpy()
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                                 random_state=seed).split(frame, groups=groups))
            assert not (set(groups[train]) & set(groups[test]))
        else:
            train, test = train_test_split(np.arange(len(frame)), test_size=.2, random_state=seed)
        saved = json.loads((run / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
        assert saved == {"train": train.tolist(), "test": test.tolist(), "phase": phase}
        distance = np.rint(cdist(codes[test], codes[train], metric="hamming").min(axis=1) * 12).astype(int)
        for value, count in zip(*np.unique(distance, return_counts=True)):
            distance_counts[int(value)] = distance_counts.get(int(value), 0) + int(count)
        for row in metrics.loc[metrics.seed.eq(seed)].itertuples(index=False):
            recipe = recipe_by_id[row.recipe_id]
            assert row.model == recipe["model"] and row.blocks == "+".join(recipe["blocks"])
            assert row.target == "raw" and row.split == phase
            assert row.n_train == len(train) and row.n_test == len(test)
            assert row.raw_feature_columns == sum(
                12 if block == "C12" else 51 if block == "Nc" else
                {"P": 596, "P12": 48, "K": 84, "E": 1056, "E1": 160, "E2": 336,
                 "Ec": 560, "N": 521, "H": 21, "D": 17}[block]
                for block in recipe["blocks"])
            assert 0 < row.selected_feature_columns <= row.raw_feature_columns
            for cost in ("feature_assembly_seconds", "preprocess_seconds", "fit_seconds",
                         "predict_seconds", "total_seconds"):
                assert np.isfinite(getattr(row, cost)) and getattr(row, cost) >= 0
            prediction_path = run / "checkpoints/cells" / row.prediction_file
            assert sha(prediction_path) == row.prediction_sha256
            prediction = pd.read_csv(prediction_path)
            assert prediction.canonical_index.tolist() == test.tolist()
            assert prediction.candidate_id.tolist() == frame.candidate_id.iloc[test].tolist()
            assert np.allclose(prediction.truth.to_numpy(), frame.gbsa.iloc[test].to_numpy(), rtol=0, atol=1e-12)
            assert prediction.min_train_hamming.tolist() == distance.tolist()
            assert np.isfinite(prediction.prediction).all()
            scores = measure(prediction.truth.to_numpy(), prediction.prediction.to_numpy())
            for key in KEYS:
                delta = abs(scores[key] - getattr(row, key))
                maximum_difference[key] = max(maximum_difference[key], delta)
                assert delta < 1e-9, (seed, row.recipe_id, key, delta)
            checked += 1
    report = {"run_id": run_id, "status": "PASS", "phase": phase,
              "prediction_files": checked, "exact_splits": len(seeds),
              "data_sha256": sha(data_path), "plan_sha256": sha(plan_path),
              "distance_counts_per_split": distance_counts,
              "metrics_recomputed": list(KEYS), "maximum_metric_difference": maximum_difference}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run_id}_prediction_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(json.dumps(audit(parser.parse_args().run_id), ensure_ascii=False))
