"""Independent fifth-round split, loss-parameter and prediction audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/surrogate_round5_20261024/runs"
OUT = ROOT / "reports/surrogate_round5_20261024"
DEV_RECIPES = {"B01", "B", "B03", "B04", "L1", "L2", "F_EQ"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measures(y: np.ndarray, p: np.ndarray, ids: np.ndarray, energy: bool) -> dict:
    n = max(1, int(np.ceil(len(y) * .1)))
    yr, pr = rankdata(y), rankdata(p)
    rho = 0.0 if np.std(pr) == 0 else float(np.corrcoef(yr, pr)[0, 1])
    true_order = np.lexsort((ids, np.round(y, 12)))
    pred_order = np.lexsort((ids, np.round(p, 12)))
    result = {"spearman": rho,
              "top10_recall": len(set(true_order[:n]) & set(pred_order[:n])) / n,
              "best10_regret": float(np.min(y[pred_order[:10]]) - np.min(y))}
    if energy:
        result.update(mae=float(np.abs(y - p).mean()),
                      rmse=float(np.sqrt(np.mean(np.square(y - p)))))
    return result


def audit(run_id: str) -> dict:
    assert run_id.startswith("surrogate_round5_")
    run = EVIDENCE / run_id
    assert (run / "DONE").is_file()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    args = config["arguments"]
    plan = json.loads((ROOT / args["plan"]).read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    data_path = ROOT / args["data"]
    assert digest(data_path).upper() == active["sha256"]
    assert manifest["canonical_data"]["sha256"].upper() == active["sha256"]
    for relative in (config["entrypoint"],
                     "scripts/reproduction/feature_round3_group_20261024.py",
                     "scripts/reproduction/refresh_benchmark_20261021.py",
                     "scripts/reproduction/refresh_features_20261021.py"):
        assert manifest["source_manifest"]["files"][relative] == digest(ROOT / relative)
    data = pd.read_csv(data_path)
    metrics = pd.read_csv(run / "metrics.csv")
    phase = args["phase"]
    seeds = range(int(args["seed-start"]), int(args["seed-start"]) + int(args["seeds"]))
    recipes = ({"B01", "B", "B03", "B04", "F_EQ", args["candidate"]}
               if args.get("candidate") else DEV_RECIPES)
    assert len(metrics) == len(seeds) * len(recipes)
    assert set(metrics.seed) == set(seeds) and set(metrics.recipe_id) == recipes
    assert len(metrics[["seed", "recipe_id"]].drop_duplicates()) == len(metrics)
    groups = data.Sequence.str[114:119].to_numpy()
    positions = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
    codes = np.array([["ACGU".index(seq[p - 1]) for p in positions]
                      for seq in data.Sequence], dtype=np.uint8)
    audited = 0
    for seed in seeds:
        if phase == "motif":
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                                 random_state=seed).split(data, groups=groups))
            assert not set(groups[train]) & set(groups[test])
        else:
            train, test = train_test_split(np.arange(len(data)), test_size=.2,
                                           random_state=seed)
        split = json.loads((run / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
        assert split == {"phase": phase, "train": train.tolist(), "test": test.tolist()}
        y_train = data.gbsa.iloc[train].to_numpy(dtype=float)
        delta = float(np.std(y_train, ddof=0))
        threshold = float(np.quantile(y_train, .2, method="linear"))
        raw_weights = np.where(y_train <= threshold, 2.0, 1.0)
        distance = np.rint(cdist(codes[test], codes[train], metric="hamming").min(axis=1) * 12).astype(int)
        predictions = {}
        for row in metrics.loc[metrics.seed.eq(seed)].itertuples(index=False):
            assert row.split == phase and row.n_train == len(train) and row.n_test == len(test)
            cell = json.loads((run / "checkpoints/cells" /
                               f"{phase}_{seed}_{row.recipe_id}.json").read_text(encoding="utf-8"))
            assert cell["prediction_file"] == row.prediction_file
            for key in ("spearman", "top10_recall", "best10_regret", "total_seconds"):
                assert abs(cell[key] - getattr(row, key)) < 1e-9
            frame = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            assert frame.canonical_index.tolist() == test.tolist()
            assert frame.candidate_id.tolist() == data.candidate_id.iloc[test].tolist()
            assert np.allclose(frame.truth.to_numpy(), data.gbsa.iloc[test].to_numpy(), atol=1e-12, rtol=0)
            assert frame.min_train_hamming.tolist() == distance.tolist()
            prediction = frame.prediction.to_numpy(dtype=float)
            assert np.isfinite(prediction).all()
            predictions[row.recipe_id] = prediction
            if row.recipe_id == "L1":
                assert abs(row.delta - delta) < 1e-10
            if row.recipe_id == "L2":
                assert abs(row.weight_threshold - threshold) < 1e-10
                assert abs(row.weight_normalizer - raw_weights.mean()) < 1e-10
                assert row.high_weight_count == int(np.sum(y_train <= threshold))
            energy = row.recipe_id != "F_EQ"
            assert row.score_unit == ("gbsa" if energy else "normalized_rank")
            if not energy:
                assert np.isnan(row.mae) and np.isnan(row.rmse)
            assert row.total_seconds >= 0
            for key, value in measures(frame.truth.to_numpy(), prediction, test, energy).items():
                assert abs(value - getattr(row, key)) < 1e-9, (seed, row.recipe_id, key)
            audited += 1
        expected = sum(rankdata(predictions[r]) for r in ("B", "B03", "B04")) / (3 * len(test))
        assert np.allclose(predictions["F_EQ"], expected, atol=1e-12, rtol=0)
    report = {"run_id": run_id, "status": "PASS", "phase": phase,
              "exact_outer_splits": len(seeds), "prediction_files": audited,
              "train_only_loss_parameters": True, "metrics_recomputed": True,
              "fusion_recomputed": True}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run_id}_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(json.dumps(audit(parser.parse_args().run_id), ensure_ascii=False))
