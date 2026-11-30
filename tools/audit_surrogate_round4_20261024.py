"""Independently check fourth-round splits, tuning boundary and predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/surrogate_round4_20261024/runs"
OUT = ROOT / "reports/surrogate_round4_20261024"
RECIPES = ("B01", "B02", "B03", "B04", "T01", "F_EQ", "F_T")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measures(y: np.ndarray, p: np.ndarray, ids: np.ndarray, energy: bool) -> dict:
    n = max(1, int(np.ceil(len(y) * .1)))
    yr = rankdata(y)
    pr = rankdata(p)
    rho = 0.0 if np.std(pr) == 0 else float(np.corrcoef(yr, pr)[0, 1])
    true_order = np.lexsort((ids, np.round(y, 12)))
    predicted_order = np.lexsort((ids, np.round(p, 12)))
    result = {"spearman": rho,
              "top10_recall": len(set(true_order[:n]) & set(predicted_order[:n])) / n,
              "best10_regret": float(np.min(y[predicted_order[:10]]) - np.min(y))}
    if energy:
        result["mae"] = float(np.abs(y - p).mean())
        result["rmse"] = float(np.sqrt(np.mean((y - p) ** 2)))
    return result


def audit(run_id: str) -> dict:
    assert run_id.startswith("surrogate_round4_")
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
    assert manifest["source_manifest"]["files"][config["entrypoint"]] == digest(ROOT / config["entrypoint"])
    data = pd.read_csv(data_path)
    metrics = pd.read_csv(run / "metrics.csv")
    phase = args["phase"]
    seeds = range(int(args["seed-start"]), int(args["seed-start"]) + int(args["seeds"]))
    assert len(metrics) == len(seeds) * len(RECIPES)
    assert set(metrics.seed) == set(seeds) and set(metrics.recipe_id) == set(RECIPES)
    assert len(metrics[["seed", "recipe_id"]].drop_duplicates()) == len(metrics)
    groups = data.Sequence.str[114:119].to_numpy()
    positions = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
    codes = np.array([["ACGU".index(sequence[p - 1]) for p in positions]
                      for sequence in data.Sequence], dtype=np.uint8)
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
        search = json.loads((run / "checkpoints" / f"search_{seed}.json").read_text(encoding="utf-8"))
        assert search["outer_train"] == train.tolist() and search["phase"] == phase
        if phase == "motif":
            expected_folds = [None] * 3
        else:
            expected_folds = list(KFold(n_splits=3, shuffle=True,
                                   random_state=seed + 400000).split(np.arange(len(train))))
        all_valid = []
        for saved, expected in zip(search["inner_folds"], expected_folds):
            if expected is not None:
                local_train, local_valid = expected
                assert saved == {"train": train[local_train].tolist(),
                                 "valid": train[local_valid].tolist()}
            assert set(saved["train"]) | set(saved["valid"]) == set(train)
            assert not set(saved["train"]) & set(saved["valid"])
            assert not set(saved["train"]) & set(test)
            assert not set(saved["valid"]) & set(test)
            if phase == "motif":
                assert not set(groups[saved["train"]]) & set(groups[saved["valid"]])
            all_valid.extend(saved["valid"])
        assert len(search["inner_folds"]) == 3
        assert len(all_valid) == len(train) and set(all_valid) == set(train)
        if phase == "motif":
            valid_group_sets = [set(groups[fold["valid"]]) for fold in search["inner_folds"]]
            assert all(not valid_group_sets[i] & valid_group_sets[j]
                       for i in range(3) for j in range(i + 1, 3))
        values = np.asarray(search["per_candidate_fold_spearman"])
        assert values.shape == (12, 3) and np.isfinite(values).all()
        assert np.allclose(values.mean(axis=1), search["mean_inner_spearman"], atol=1e-12)
        assert search["selected_grid_index"] == int(np.argmax(values.mean(axis=1)))
        assert search["inner_fit_count"] == 36
        distance = np.rint(cdist(codes[test], codes[train], metric="hamming").min(axis=1) * 12).astype(int)
        predictions = {}
        for row in metrics.loc[metrics.seed.eq(seed)].itertuples(index=False):
            assert row.split == phase and row.n_train == len(train) and row.n_test == len(test)
            path = run / "checkpoints/cells" / row.prediction_file
            frame = pd.read_csv(path)
            assert frame.canonical_index.tolist() == test.tolist()
            assert frame.candidate_id.tolist() == data.candidate_id.iloc[test].tolist()
            assert np.allclose(frame.truth.to_numpy(), data.gbsa.iloc[test].to_numpy(), atol=1e-12, rtol=0)
            assert frame.min_train_hamming.tolist() == distance.tolist()
            p = frame.prediction.to_numpy(dtype=float)
            assert np.isfinite(p).all()
            predictions[row.recipe_id] = p
            if row.recipe_id == "T01":
                assert row.selected_grid_index == search["selected_grid_index"]
                assert row.inner_fit_count == 36
            if row.recipe_id.startswith("F_"):
                assert row.score_unit == "normalized_rank"
                assert not hasattr(row, "mae") or np.isnan(row.mae)
            else:
                assert row.score_unit == "gbsa"
            calculated = measures(frame.truth.to_numpy(), p, test,
                                  not row.recipe_id.startswith("F_"))
            for key, value in calculated.items():
                assert abs(value - getattr(row, key)) < 1e-9, (seed, row.recipe_id, key)
            audited += 1
        for name, members in (("F_EQ", ("B02", "B03", "B04")),
                              ("F_T", ("T01", "B03", "B04"))):
            expected = sum((rankdata(predictions[m]) for m in members)) / (3 * len(test))
            assert np.allclose(predictions[name], expected, atol=1e-12, rtol=0)
    report = {"run_id": run_id, "status": "PASS", "phase": phase,
              "exact_outer_splits": len(seeds), "inner_search_decisions": len(seeds),
              "prediction_files": audited, "metrics_recomputed": True,
              "fusion_recomputed": True}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run_id}_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(json.dumps(audit(parser.parse_args().run_id), ensure_ascii=False))

