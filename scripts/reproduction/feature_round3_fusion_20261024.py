"""Rank fusion with weights chosen only on training-internal validation."""
from __future__ import annotations

import argparse
import hashlib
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

from scripts.reproduction.feature_round3_group_20261024 import (
    atomic_csv, atomic_json, blocks_from_sequences, fit_predict, inner_splits)
from scripts.reproduction.refresh_benchmark_20261021 import spearman


def rank_score(truth: np.ndarray, score: np.ndarray) -> dict[str, float]:
    top = max(1, int(np.ceil(len(truth) * .1)))
    return {"spearman": spearman(truth, score),
            "top10_recall": len(set(np.argsort(truth)[:top]) & set(np.argsort(score)[:top])) / top,
            "best10_regret": float(np.min(truth[np.argsort(score)[:10]]) - np.min(truth))}


def read_outer(source: Path, seed: int, phase: str, recipe_ids: list[str]) -> tuple[list[pd.DataFrame], dict]:
    rows = pd.read_csv(source / "metrics.csv")
    group = rows.loc[rows.seed.eq(seed)]
    members = []
    costs = {}
    for recipe_id in recipe_ids:
        row = group.loc[group.recipe_id.eq(recipe_id)]
        assert len(row) == 1
        row = row.iloc[0]
        prediction = pd.read_csv(source / "checkpoints/cells" / row.prediction_file)
        members.append(prediction)
        costs[recipe_id] = {"fit_seconds": float(row.fit_seconds),
                            "assembly_predict_seconds": float(row.feature_assembly_seconds +
                                                              row.predict_seconds),
                            "group_selection_seconds": float(row.group_selection_seconds)}
    first = members[0]
    for member in members[1:]:
        assert first.candidate_id.equals(member.candidate_id)
        assert first.canonical_index.equals(member.canonical_index)
        assert first.min_train_hamming.equals(member.min_train_hamming)
        assert np.array_equal(first.truth.to_numpy(), member.truth.to_numpy())
    return members, costs


def choose_weights(plan: dict, frame: pd.DataFrame, blocks: dict,
                   outer_train: np.ndarray, seed: int, phase: str) -> dict:
    start = time.perf_counter()
    target = frame.gbsa.to_numpy(dtype=float)
    splits = inner_splits(frame, outer_train, seed, phase,
                          plan["group_selection"]["inner_splits"])
    features = {
        "B02": blocks["P12"],
        "B03": np.concatenate([blocks["P"], blocks["E"]], axis=1),
        "B04": np.concatenate([blocks["P"], blocks["K"], blocks["E"]], axis=1),
    }
    inner = []
    for train, valid in splits:
        ranks = []
        costs = []
        for recipe_id, model in (("B02", "XGB"), ("B03", "CatBoost"), ("B04", "RF")):
            prediction, cost = fit_predict(features[recipe_id], target, train, valid, model, seed)
            ranks.append(rankdata(prediction) / len(prediction))
            costs.append(cost)
        inner.append({"train": train.tolist(), "valid": valid.tolist(),
                      "truth": target[valid].tolist(),
                      "ranks": [rank.tolist() for rank in ranks],
                      "model_fit_seconds": [cost["fit_seconds"] for cost in costs]})
    weights = [np.asarray(entry, dtype=float) for entry in plan["fusion"]["weight_grid"]]
    candidate_scores = []
    for weight in weights:
        values = []
        for split in inner:
            ranks = np.asarray(split["ranks"], dtype=float)
            prediction = weight @ ranks
            values.append(spearman(np.asarray(split["truth"]), prediction))
        candidate_scores.append(float(np.mean(values)))
    best = max(range(len(weights)), key=lambda index: (candidate_scores[index], -index))
    return {"seed": seed, "phase": phase, "outer_train": outer_train.tolist(),
            "inner_splits": inner, "candidate_mean_spearman": candidate_scores,
            "chosen_weight_index": best, "chosen_weights": weights[best].tolist(),
            "weight_selection_seconds": time.perf_counter() - start}


def one_seed(seed: int, phase: str, frame: pd.DataFrame, blocks: dict,
             plan: dict, source: Path, promoted_group: str | None,
             variants: list[str], cells: Path) -> list[dict]:
    outer = json.loads((source / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
    assert outer["phase"] == phase
    train = np.asarray(outer["train"], dtype=int)
    member_ids = ["B02", "B03", "B04"]
    members, costs = read_outer(source, seed, phase,
                                member_ids + ([promoted_group] if promoted_group else []))
    first = members[0]
    truth = first.truth.to_numpy(dtype=float)
    ranks = np.array([rankdata(member.prediction.to_numpy()) / len(member)
                      for member in members[:3]])
    weight_record = None
    if "F_W3" in variants:
        weight_path = cells.parent / f"weights_{seed}.json"
        if weight_path.is_file():
            weight_record = json.loads(weight_path.read_text(encoding="utf-8"))
            assert weight_record["outer_train"] == train.tolist()
        else:
            weight_record = choose_weights(plan, frame, blocks, train, seed, phase)
            atomic_json(weight_path, weight_record)
    scores = {"F_EQ": np.mean(ranks, axis=0)}
    if weight_record:
        scores["F_W3"] = np.asarray(weight_record["chosen_weights"]) @ ranks
    if promoted_group and "F_REPLACE" in variants:
        replacement_rank = rankdata(members[3].prediction.to_numpy()) / len(first)
        scores["F_REPLACE"] = np.mean(np.vstack((replacement_rank, ranks[1:])), axis=0)
    assert set(scores) == set(variants)
    rows = []
    for recipe_id, prediction in scores.items():
        checkpoint_path = cells / f"{phase}_{seed}_{recipe_id}.json"
        if checkpoint_path.is_file():
            rows.append(json.loads(checkpoint_path.read_text(encoding="utf-8")))
            continue
        output = first[["canonical_index", "candidate_id", "truth", "min_train_hamming"]].copy()
        output["prediction"] = prediction
        prediction_file = f"{phase}_{seed}_{recipe_id}.csv"
        atomic_csv(cells / prediction_file, output)
        used = ([promoted_group, "B03", "B04"] if recipe_id == "F_REPLACE" else member_ids)
        row = {"seed": seed, "split": phase, "recipe_id": recipe_id,
               "members": "+".join(used), "score_unit": "normalized_rank",
               "n_test": len(truth), **rank_score(truth, prediction),
               "member_fit_seconds": sum(costs[r]["fit_seconds"] for r in used),
               "member_assembly_predict_seconds": sum(costs[r]["assembly_predict_seconds"] for r in used),
               "group_selection_seconds": costs[promoted_group]["group_selection_seconds"]
               if recipe_id == "F_REPLACE" else 0.0,
               "weight_selection_seconds": weight_record["weight_selection_seconds"]
               if recipe_id == "F_W3" else 0.0,
               "weight_index": weight_record["chosen_weight_index"]
               if recipe_id == "F_W3" else 0,
               "prediction_file": prediction_file}
        atomic_json(checkpoint_path, row)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--phase", choices=["random", "motif"], required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--promoted-group", default="")
    parser.add_argument("--variants-file", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    plan_path = ROOT / args.plan
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frozen = json.loads(plan_path.with_name("FROZEN.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == frozen["plan_sha256"]
    assert args.data == plan["data"] and args.workers <= plan["max_training_workers"]
    expected = (plan["seeds"]["development_motif"] if args.phase == "motif" else
                plan["seeds"]["conditional_confirmation_random"] if args.seeds == 100 else
                plan["seeds"]["development_random"])
    assert ({"start": args.seed_start, "count": args.seeds} == expected or
            (args.smoke and args.phase == "random" and args.seed_start == 41001
             and args.seeds == 1))
    assert args.promoted_group in ("", "S01", "S02")
    variants = (["F_EQ", "F_W3"] + (["F_REPLACE"] if args.promoted_group else []))
    if args.variants_file:
        variants = json.loads((ROOT / args.variants_file).read_text(encoding="utf-8"))["recipe_ids"]
        assert variants and len(variants) == len(set(variants))
        assert set(variants) <= {"F_EQ", "F_W3", "F_REPLACE"}
        assert "F_EQ" in variants and ("F_REPLACE" not in variants or args.promoted_group)
    frame = pd.read_csv(ROOT / args.data)
    source = ROOT / args.source_run
    assert source.name.startswith("feature_round3_group_") and (source / "DONE").is_file()
    assert len(frame) == 2004 and frame.Sequence.is_unique
    blocks = blocks_from_sequences(frame.Sequence)
    cells = ROOT / args.log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    rows = []
    for offset in range(0, len(seeds), args.workers):
        batch = Parallel(n_jobs=args.workers)(
            delayed(one_seed)(seed, args.phase, frame, blocks, plan, source,
                              args.promoted_group or None, variants, cells)
            for seed in seeds[offset:offset + args.workers])
        rows.extend(record for group in batch for record in group)
        atomic_csv(ROOT / args.output, pd.DataFrame(rows))
        atomic_json(cells.parent / "progress.json",
                    {"phase": args.phase, "completed_seeds": offset + len(batch),
                     "rows": len(rows), "expected_rows": args.seeds * len(variants)})
        print(json.dumps({"phase": args.phase, "completed_seeds": offset + len(batch),
                          "rows": len(rows)}), flush=True)
    assert len(rows) == args.seeds * len(variants)


if __name__ == "__main__":
    main()
