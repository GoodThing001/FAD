"""Independent split, selection-boundary and prediction audit for round three."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import GroupShuffleSplit, train_test_split


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/feature_round3_20261024/runs"
OUT = ROOT / "reports/feature_round3_20261024"
KEYS = ("spearman", "mae", "rmse", "top10_recall", "best10_regret")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measures(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    rank = 0.0 if np.std(prediction) == 0 or np.std(truth) == 0 else float(
        pearsonr(rankdata(truth), rankdata(prediction))[0])
    top = max(1, int(np.ceil(len(truth) * .1)))
    actual = set(np.argsort(truth)[:top])
    proposed = set(np.argsort(prediction)[:top])
    return {"spearman": rank, "mae": float(np.abs(truth - prediction).mean()),
            "rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
            "top10_recall": len(actual & proposed) / top,
            "best10_regret": float(np.min(truth[np.argsort(prediction)[:10]]) - np.min(truth))}


def audit(run_id: str) -> dict:
    assert run_id.startswith("feature_round3_group_")
    run = EVIDENCE / run_id
    assert (run / "DONE").is_file()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    args = config["arguments"]
    plan_path = ROOT / args["plan"]
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frozen = json.loads(plan_path.with_name("FROZEN.json").read_text(encoding="utf-8"))
    assert digest(plan_path) == frozen["plan_sha256"]
    data_path = ROOT / args["data"]
    data = pd.read_csv(data_path)
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    assert digest(data_path).upper() == active["sha256"]
    assert manifest["canonical_data"]["sha256"].upper() == active["sha256"]
    registry = pd.read_csv(ROOT / "data/registry.csv")
    registered = registry.loc[registry.dataset_id.eq(active["dataset_id"]) &
                              registry.status.eq("canonical")]
    assert len(registered) == 1 and registered.iloc[0].source_path == args["data"]
    assert str(registered.iloc[0].sha256).upper() == active["sha256"]
    assert manifest["source_manifest"]["files"][
        "scripts/reproduction/feature_round3_group_20261024.py"] == digest(
            ROOT / "scripts/reproduction/feature_round3_group_20261024.py")
    phase = args["phase"]
    seeds = range(int(args["seed-start"]), int(args["seed-start"]) + int(args["seeds"]))
    recipes = plan["recipes"]
    if args.get("recipe-ids-file"):
        ids = json.loads((ROOT / args["recipe-ids-file"]).read_text(encoding="utf-8"))["recipe_ids"]
        recipes = [recipe for recipe in recipes if recipe["id"] in ids]
    recipe_by_id = {recipe["id"]: recipe for recipe in recipes}
    rows = pd.read_csv(run / "metrics.csv")
    assert len(rows) == len(seeds) * len(recipes)
    assert len(rows[["seed", "recipe_id"]].drop_duplicates()) == len(rows)
    assert set(rows.seed) == set(seeds) and set(rows.recipe_id) == set(recipe_by_id)
    codes = np.array([["ACGU".index(seq[p - 1]) for p in
                       (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)]
                      for seq in data.Sequence], dtype=np.uint8)
    groups = data.Sequence.str[114:119].to_numpy()
    audited = 0
    group_decisions = 0
    for seed in seeds:
        if phase == "motif":
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                                 random_state=seed).split(data, groups=groups))
            assert not set(groups[train]) & set(groups[test])
        else:
            train, test = train_test_split(np.arange(len(data)), test_size=.2,
                                           random_state=seed)
        saved = json.loads((run / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
        assert saved == {"phase": phase, "train": train.tolist(), "test": test.tolist()}
        distance = np.rint(cdist(codes[test], codes[train], metric="hamming").min(axis=1) * 12).astype(int)
        selection_path = run / "checkpoints" / f"selection_{seed}.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else None
        if selection:
            assert selection["outer_train"] == train.tolist()
            inner = selection["inner_splits"]
            assert len(inner) == plan["group_selection"]["inner_splits"]
            for i, entry in enumerate(inner):
                inner_seed = seed * 10 + i + 1
                if phase == "motif":
                    local_train, local_valid = next(GroupShuffleSplit(
                        n_splits=1, test_size=.2, random_state=inner_seed).split(
                            train, groups=groups[train]))
                    expected_train, expected_valid = train[local_train], train[local_valid]
                    assert not set(groups[expected_train]) & set(groups[expected_valid])
                else:
                    expected_train, expected_valid = train_test_split(
                        train, test_size=.2, random_state=inner_seed)
                assert entry == {"train": expected_train.tolist(), "valid": expected_valid.tolist()}
                assert not set(entry["train"]) & set(test)
                assert not set(entry["valid"]) & set(test)
            group_names = [f"G_{p}_{q}" for p, q in itertools.combinations(range(115, 120), 2)]
            scores = selection["scores"]
            first = max(group_names, key=lambda name: (scores[name]["mean_spearman"],
                                                       -group_names.index(name)))
            second = max((name for name in group_names if name != first),
                         key=lambda name: (scores[first + "+" + name]["mean_spearman"],
                                           -group_names.index(name)))
            assert selection["selected_one"] == [first]
            assert selection["selected_two"] == [first, second]
            assert len(scores) == 20
            group_decisions += 1
        for row in rows.loc[rows.seed.eq(seed)].itertuples(index=False):
            recipe = recipe_by_id[row.recipe_id]
            assert row.model == recipe["model"] and row.target == "raw" and row.split == phase
            assert row.n_train == len(train) and row.n_test == len(test)
            chosen = selection["selected_one"] if row.recipe_id == "S01" else (
                selection["selected_two"] if row.recipe_id == "S02" else [])
            if chosen:
                assert row.selected_groups == "+".join(chosen)
            else:
                assert pd.isna(row.selected_groups)
            actual = [part for part in recipe["blocks"] if not part.startswith("selected_")] + chosen
            assert row.blocks == "+".join(actual)
            widths = {"P": 596, "P12": 48, "K": 84, "E": 1056, "E1": 160}
            assert row.raw_feature_columns == sum(widths.get(part, 16) for part in actual)
            for cost in ("feature_assembly_seconds", "group_selection_seconds", "preprocess_seconds",
                         "fit_seconds", "predict_seconds", "total_seconds"):
                assert np.isfinite(getattr(row, cost)) and getattr(row, cost) >= 0
            prediction = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            assert prediction.canonical_index.tolist() == test.tolist()
            assert prediction.candidate_id.tolist() == data.candidate_id.iloc[test].tolist()
            assert np.allclose(prediction.truth.to_numpy(), data.gbsa.iloc[test].to_numpy(), atol=1e-12, rtol=0)
            assert prediction.min_train_hamming.tolist() == distance.tolist()
            assert np.isfinite(prediction.prediction).all()
            scores = measures(prediction.truth.to_numpy(), prediction.prediction.to_numpy())
            for key in KEYS:
                assert abs(scores[key] - getattr(row, key)) < 1e-9, (seed, row.recipe_id, key)
            audited += 1
    report = {"run_id": run_id, "status": "PASS", "phase": phase,
              "exact_outer_splits": len(seeds), "train_internal_group_decisions": group_decisions,
              "prediction_files": audited, "metrics_recomputed": list(KEYS)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run_id}_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(json.dumps(audit(parser.parse_args().run_id)))
