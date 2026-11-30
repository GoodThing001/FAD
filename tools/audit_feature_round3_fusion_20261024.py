"""Check train-only weight choice and each derived rank-fusion prediction."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from scripts.reproduction.refresh_benchmark_20261021 import spearman


EVIDENCE = ROOT / "evidence/feature_round3_20261024/runs"
OUT = ROOT / "reports/feature_round3_20261024"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measures(y: np.ndarray, score: np.ndarray, canonical_index: np.ndarray) -> dict:
    top = max(1, int(np.ceil(len(y) * .1)))
    order = np.lexsort((canonical_index, np.round(score, 12)))
    return {"spearman": spearman(y, score),
            "top10_recall": len(set(np.argsort(y)[:top]) & set(order[:top])) / top,
            "best10_regret": float(np.min(y[order[:10]]) - np.min(y))}


def tied_at_boundary(score: np.ndarray, count: int) -> bool:
    rounded = np.sort(np.round(score, 12))
    return count < len(rounded) and rounded[count - 1] == rounded[count]


def audit(run_id: str) -> dict:
    assert run_id.startswith("feature_round3_fusion_")
    run = EVIDENCE / run_id
    assert (run / "DONE").is_file()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    args = config["arguments"]
    plan = json.loads((ROOT / args["plan"]).read_text(encoding="utf-8"))
    assert manifest["source_manifest"]["files"][
        "scripts/reproduction/feature_round3_fusion_20261024.py"] == digest(
            ROOT / "scripts/reproduction/feature_round3_fusion_20261024.py")
    source = EVIDENCE / Path(args["source-run"]).name
    source_audit = json.loads((OUT / f"{source.name}_audit.json").read_text(encoding="utf-8"))
    assert source_audit["status"] == "PASS"
    data = pd.read_csv(ROOT / args["data"])
    phase = args["phase"]
    promoted = args.get("promoted-group") or None
    variants = (["F_EQ", "F_W3"] + (["F_REPLACE"] if promoted else []))
    if args.get("variants-file"):
        variants = json.loads((ROOT / args["variants-file"]).read_text(encoding="utf-8"))["recipe_ids"]
    seed_start = int(args["seed-start"])
    seeds = range(seed_start, seed_start + int(args["seeds"]))
    rows = pd.read_csv(run / "metrics.csv")
    assert len(rows) == len(seeds) * len(variants)
    assert len(rows[["seed", "recipe_id"]].drop_duplicates()) == len(rows)
    source_rows = pd.read_csv(source / "metrics.csv")
    checked = 0
    canonical_rows = []
    tie_differences = []
    for seed in seeds:
        outer = json.loads((source / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
        outer_train = set(outer["train"])
        outer_test = set(outer["test"])
        selection = None
        if "F_W3" in variants:
            selection = json.loads((run / "checkpoints" / f"weights_{seed}.json").read_text(encoding="utf-8"))
            assert selection["outer_train"] == outer["train"]
            assert len(selection["inner_splits"]) == 2
            for i, inner in enumerate(selection["inner_splits"]):
                inner_seed = seed * 10 + i + 1
                if phase == "motif":
                    groups = data.Sequence.str[114:119].to_numpy()
                    local_tr, local_va = next(GroupShuffleSplit(
                        n_splits=1, test_size=.2, random_state=inner_seed).split(
                            outer["train"], groups=groups[outer["train"]]))
                    expected_tr = np.asarray(outer["train"])[local_tr]
                    expected_va = np.asarray(outer["train"])[local_va]
                else:
                    expected_tr, expected_va = train_test_split(
                        np.asarray(outer["train"]), test_size=.2, random_state=inner_seed)
                assert inner["train"] == expected_tr.tolist()
                assert inner["valid"] == expected_va.tolist()
                assert set(inner["train"]) <= outer_train and set(inner["valid"]) <= outer_train
                assert not set(inner["train"]) & outer_test
                assert not set(inner["valid"]) & outer_test
                assert np.allclose(inner["truth"], data.gbsa.iloc[inner["valid"]].to_numpy(),
                                   atol=1e-12, rtol=0)
                assert np.asarray(inner["ranks"]).shape == (3, len(inner["valid"]))
            candidate_scores = []
            for weight in plan["fusion"]["weight_grid"]:
                values = [spearman(np.asarray(inner["truth"]),
                                   np.asarray(weight) @ np.asarray(inner["ranks"]))
                          for inner in selection["inner_splits"]]
                candidate_scores.append(float(np.mean(values)))
            assert np.allclose(candidate_scores, selection["candidate_mean_spearman"], atol=1e-12, rtol=0)
            best = max(range(len(candidate_scores)), key=lambda index: (candidate_scores[index], -index))
            assert selection["chosen_weight_index"] == best
            assert np.allclose(selection["chosen_weights"], plan["fusion"]["weight_grid"][best])
        prediction_by_id = {}
        for recipe_id in ["B02", "B03", "B04"] + ([promoted] if promoted else []):
            record = source_rows.loc[source_rows.seed.eq(seed) & source_rows.recipe_id.eq(recipe_id)]
            assert len(record) == 1
            prediction_by_id[recipe_id] = pd.read_csv(
                source / "checkpoints/cells" / record.iloc[0].prediction_file)
        first = prediction_by_id["B02"]
        ranks = np.array([rankdata(prediction_by_id[r].prediction.to_numpy()) / len(first)
                          for r in ("B02", "B03", "B04")])
        expected = {"F_EQ": np.mean(ranks, axis=0)}
        if selection:
            expected["F_W3"] = np.asarray(selection["chosen_weights"]) @ ranks
        if promoted and "F_REPLACE" in variants:
            replacement = rankdata(prediction_by_id[promoted].prediction.to_numpy()) / len(first)
            expected["F_REPLACE"] = np.mean(np.vstack((replacement, ranks[1:])), axis=0)
        assert set(expected) == set(variants)
        for recipe_id, score in expected.items():
            metric_row = rows.loc[rows.seed.eq(seed) & rows.recipe_id.eq(recipe_id)]
            assert len(metric_row) == 1
            metric_row = metric_row.iloc[0]
            prediction = pd.read_csv(run / "checkpoints/cells" / metric_row.prediction_file)
            assert prediction.canonical_index.tolist() == outer["test"]
            assert prediction.candidate_id.equals(first.candidate_id)
            assert prediction.min_train_hamming.equals(first.min_train_hamming)
            assert np.array_equal(prediction.truth.to_numpy(), first.truth.to_numpy())
            assert np.allclose(prediction.prediction.to_numpy(), score, atol=1e-15, rtol=0)
            values = measures(first.truth.to_numpy(), score,
                              first.canonical_index.to_numpy())
            assert abs(values["spearman"] - metric_row.spearman) < 1e-9
            for key, cutoff in (("top10_recall", max(1, int(np.ceil(len(score) * .1)))),
                                ("best10_regret", 10)):
                if abs(values[key] - metric_row[key]) >= 1e-9:
                    assert tied_at_boundary(score, cutoff), (
                        seed, recipe_id, key, values[key], metric_row[key])
                    tie_differences.append({"seed": seed, "recipe_id": recipe_id,
                                            "metric": key,
                                            "run_value": float(metric_row[key]),
                                            "canonical_value": values[key]})
            assert metric_row.score_unit == "normalized_rank"
            canonical_rows.append({**metric_row.to_dict(), **values})
            checked += 1
    canonical_file = f"{run_id}_canonical_metrics.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(canonical_rows).to_csv(OUT / canonical_file, index=False)
    result = {"run_id": run_id, "status": "PASS", "exact_outer_splits": len(seeds),
              "train_only_weight_decisions": len(seeds) if "F_W3" in variants else 0,
              "derived_prediction_files": checked,
              "canonical_metrics_file": canonical_file,
              "raw_metric_tie_differences": tie_differences,
              "energy_error_metrics": "not_applicable"}
    (OUT / f"{run_id}_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(json.dumps(audit(parser.parse_args().run_id)))
