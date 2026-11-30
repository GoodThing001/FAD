"""Four-arm feedback replay on the current 149 nt sequence table."""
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

from scripts.reproduction.feature_round3_group_20261024 import atomic_csv, atomic_json, blocks_from_sequences
from scripts.reproduction.refresh_features_20261021 import POSITIONS
from scripts.reproduction.surrogate_round6_replay_20261024_v2 import (
    fit_predict, ordered_low, prediction_table, score, split_and_order,
)

ARMS = ("A_random", "B_xgb_dynamic", "C_xgb_static", "D_rf_dynamic")
FEATURE = {"B_xgb_dynamic": ("P12", "XGB"),
           "C_xgb_static": ("P12", "XGB"),
           "D_rf_dynamic": ("P", "RF")}
ZERO_COST = {"preprocess_seconds": 0.0, "fit_seconds": 0.0,
             "predict_seconds": 0.0}


def choose(arm: str, pool: np.ndarray, prediction: np.ndarray | None,
           seed: int, batch: int, static_order: np.ndarray | None = None) -> np.ndarray:
    if arm == "A_random":
        return np.random.default_rng(seed + 900000 + batch).choice(
            pool, size=20, replace=False).astype(int)
    if arm == "C_xgb_static":
        assert static_order is not None and len(static_order) >= 20 * batch
        return static_order[20 * (batch - 1):20 * batch]
    assert prediction is not None and len(prediction) == len(pool)
    return pool[ordered_low(prediction, pool)[:20]]


def initial_scores(seed: int, initial: np.ndarray, p0: np.ndarray, y: np.ndarray,
                   ids: np.ndarray, x: dict, cells: Path, recipe: str) -> tuple[np.ndarray, dict, str]:
    path = cells / f"initial_{seed}_{recipe}.csv"
    meta = cells / f"initial_{seed}_{recipe}.json"
    if meta.exists():
        values = pd.read_csv(path)
        assert values.canonical_index.tolist() == p0.tolist()
        return values.prediction.to_numpy(float), json.loads(meta.read_text(encoding="utf-8")), path.name
    block, model = ("P12", "XGB") if recipe == "XGB_P12" else ("P", "RF")
    predictions, cost = fit_predict(x[block], y[initial], initial, [p0], model, seed)
    atomic_csv(path, prediction_table(p0, ids, predictions[0]))
    atomic_json(meta, cost)
    return predictions[0], cost, path.name


def static_ranking(seed: int, p0: np.ndarray, scores: np.ndarray,
                   ids: np.ndarray, cells: Path) -> tuple[np.ndarray, str]:
    path = cells / f"static_{seed}_C_xgb_static.csv"
    order = p0[ordered_low(scores, p0)]
    if path.exists():
        saved = pd.read_csv(path)
        assert saved.canonical_index.tolist() == order.tolist()
    else:
        lookup = dict(zip(p0.tolist(), scores.tolist()))
        atomic_csv(path, pd.DataFrame({"rank": np.arange(1, len(p0) + 1),
                                       "canonical_index": order,
                                       "candidate_id": ids[order],
                                       "prediction": [lookup[int(i)] for i in order]}))
    return order, path.name


def replay_seed(seed: int, frame: pd.DataFrame, x: dict, codes: np.ndarray,
                cells: Path, arms: tuple[str, ...], batches: int = 5) -> list[dict]:
    cells.mkdir(parents=True, exist_ok=True)
    ordered, holdout, _ = split_and_order(len(frame), seed)
    initial, p0 = ordered[:200], ordered[200:]
    y = frame.gbsa.to_numpy(float)
    ids = frame.candidate_id.to_numpy()
    motif = frame.Sequence.str[114:119].to_numpy()
    top_count = int(np.ceil(len(p0) * .1))
    p0_top = set(p0[ordered_low(y[p0], p0)[:top_count]])
    p0_best = float(np.min(y[p0]))
    xgb_pred = xgb_cost = xgb_file = None
    if "B_xgb_dynamic" in arms or "C_xgb_static" in arms:
        xgb_pred, xgb_cost, xgb_file = initial_scores(
            seed, initial, p0, y, ids, x, cells, "XGB_P12")
    static_order = static_file = None
    if "C_xgb_static" in arms:
        static_order, static_file = static_ranking(seed, p0, xgb_pred, ids, cells)
    rf_pred = rf_cost = rf_file = None
    if "D_rf_dynamic" in arms:
        rf_pred, rf_cost, rf_file = initial_scores(
            seed, initial, p0, y, ids, x, cells, "RF_P")
    rows = []
    for arm in arms:
        known = initial.copy()
        queried = np.empty(0, dtype=int)
        pool_pred = (xgb_pred if arm in ("B_xgb_dynamic", "C_xgb_static") else
                     rf_pred if arm == "D_rf_dynamic" else None)
        pool_file = (xgb_file if arm in ("B_xgb_dynamic", "C_xgb_static") else
                     rf_file if arm == "D_rf_dynamic" else None)
        initial_cost = (xgb_cost if arm in ("B_xgb_dynamic", "C_xgb_static") else
                        rf_cost if arm == "D_rf_dynamic" else ZERO_COST)
        for batch in range(1, batches + 1):
            stem = f"replay_{seed}_{arm}_{batch}"
            cell = cells / (stem + ".json")
            pool = p0[~np.isin(p0, queried)]
            if cell.exists():
                row = json.loads(cell.read_text(encoding="utf-8"))
                chosen = pd.read_csv(cells / row["query_file"]).canonical_index.to_numpy(int)
                if row.get("next_pool_prediction_file"):
                    pool_file = row["next_pool_prediction_file"]
                    pred_table = pd.read_csv(cells / pool_file)
                    pool_pred = pred_table.prediction.to_numpy(float)
                elif arm in ("B_xgb_dynamic", "D_rf_dynamic"):
                    pool_pred = None
            else:
                selection_cost = initial_cost if batch == 1 else ZERO_COST
                prediction_at_selection = None
                if arm in ("B_xgb_dynamic", "D_rf_dynamic"):
                    assert pool_pred is not None and len(pool_pred) == len(pool)
                    pred_table = pd.read_csv(cells / pool_file)
                    assert pred_table.canonical_index.tolist() == pool.tolist()
                    prediction_at_selection = pool_pred
                elif arm == "C_xgb_static":
                    prediction_at_selection = xgb_pred
                t = time.perf_counter()
                chosen = choose(arm, pool, prediction_at_selection, seed, batch, static_order)
                policy_seconds = time.perf_counter() - t
                assert len(chosen) == 20 and len(np.unique(chosen)) == 20
                assert set(chosen).issubset(set(pool))
                distances = np.count_nonzero(codes[chosen, None, :] !=
                                             codes[known][None, :, :], axis=2).min(axis=1)
                lookup = (dict(zip(p0.tolist(), xgb_pred.tolist())) if arm == "C_xgb_static" else
                          dict(zip(pool.tolist(), pool_pred.tolist())) if pool_pred is not None else {})
                returned = y[chosen]
                new_known = np.concatenate((known, chosen))
                new_queried = np.concatenate((queried, chosen))
                next_file = None
                feedback_cost = ZERO_COST
                if arm in ("B_xgb_dynamic", "D_rf_dynamic"):
                    future_pool = p0[~np.isin(p0, new_queried)]
                    block, model = FEATURE[arm]
                    post, feedback_cost = fit_predict(
                        x[block], y[new_known], new_known,
                        [future_pool] if batch < batches else [], model, seed)
                    pool_pred = post[0] if post else None
                    if pool_pred is not None:
                        next_file = stem + "_nextpool.csv"
                        atomic_csv(cells / next_file, prediction_table(future_pool, ids, pool_pred))
                query_file = stem + "_queries.csv"
                atomic_csv(cells / query_file, pd.DataFrame({
                    "canonical_index": chosen, "candidate_id": ids[chosen],
                    "prediction_at_selection": [lookup.get(int(j), np.nan) for j in chosen],
                    "returned_gbsa": returned, "distance_to_known": distances,
                    "first_fragment": motif[chosen]}))
                final_cost = ZERO_COST
                holdout_file = None
                holdout_metrics = {}
                if batch == batches:
                    evaluation, final_cost = fit_predict(
                        x["P12"], y[new_known], new_known, [holdout], "XGB", seed)
                    holdout_file = stem + "_final_holdout.csv"
                    atomic_csv(cells / holdout_file,
                               prediction_table(holdout, ids, evaluation[0], y[holdout]))
                    holdout_metrics = {"holdout_" + k: v for k, v in
                                       score(y[holdout], evaluation[0], holdout).items()}
                row = {"mode": "replay", "seed": seed, "arm": arm, "batch": batch,
                       "n_initial": 200, "n_queried": 20 * batch,
                       "n_known": len(new_known), "n_pool_remaining": len(p0) - 20 * batch,
                       "p0_best": p0_best, "p0_top_count": top_count,
                       "discovery_regret": float(np.min(y[new_queried]) - p0_best),
                       "cumulative_best_gbsa": float(np.min(y[new_known])),
                       "pool_top10_recall": len(p0_top & set(new_queried)) / top_count,
                       "batch_mean_distance_to_known": float(np.mean(distances)),
                       "batch_min_distance_to_known": int(np.min(distances)),
                       "batch_distinct_first_fragments": len(set(motif[chosen])),
                       "batch_novel_first_fragments": len(set(motif[chosen]) - set(motif[known])),
                       "selection_preprocess_seconds": selection_cost["preprocess_seconds"],
                       "selection_fit_seconds": selection_cost["fit_seconds"],
                       "selection_predict_seconds": selection_cost["predict_seconds"],
                       "policy_select_seconds": policy_seconds,
                       "feedback_preprocess_seconds": feedback_cost["preprocess_seconds"],
                       "feedback_fit_seconds": feedback_cost["fit_seconds"],
                       "feedback_predict_seconds": feedback_cost["predict_seconds"],
                       "evaluation_preprocess_seconds": final_cost["preprocess_seconds"],
                       "evaluation_fit_seconds": final_cost["fit_seconds"],
                       "evaluation_predict_seconds": final_cost["predict_seconds"],
                       "selection_prediction_file": pool_file if arm != "A_random" else None,
                       "static_ranking_file": static_file if arm == "C_xgb_static" else None,
                       "next_pool_prediction_file": next_file,
                       "query_file": query_file,
                       "final_holdout_prediction_file": holdout_file,
                       **holdout_metrics}
                row["total_seconds"] = float(policy_seconds + sum(
                    row[f"{part}_{stage}_seconds"] for part in
                    ("selection", "feedback", "evaluation") for stage in
                    ("preprocess", "fit", "predict")))
                atomic_json(cell, row)
                if next_file:
                    pool_file = next_file
            known = np.concatenate((known, chosen))
            queried = np.concatenate((queried, chosen))
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["development", "confirmation"], required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    assert args.data == plan["data"] and 1 <= args.workers <= plan["max_training_workers"]
    block = plan["seeds"]["conditional_confirmation" if args.mode == "confirmation" else "development"]
    assert {"start": args.seed_start, "count": args.seeds} == block or (
        args.smoke and {"start": args.seed_start, "count": args.seeds} == plan["seeds"]["smoke"])
    frame = pd.read_csv(ROOT / args.data)
    assert len(frame) == 2004 and frame.Sequence.is_unique
    assert frame.Sequence.str.len().eq(149).all() and np.isfinite(frame.gbsa).all()
    reference = json.loads((ROOT / "data/latest_20261021/reference.json").read_text(encoding="utf-8"))
    assert reference["mutation_positions_1based"] == plan["design_positions_1based"] == POSITIONS
    blocks = blocks_from_sequences(frame.Sequence)
    x = {"P12": blocks["P12"], "P": blocks["P"]}
    codes = np.array([["ACGU".index(seq[p - 1]) for p in POSITIONS]
                      for seq in frame.Sequence], dtype=np.uint8)
    cells = ROOT / args.log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    all_rows = []
    arms = ("B_xgb_dynamic", "D_rf_dynamic") if args.mode == "confirmation" else ARMS
    batches = 5
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    for offset in range(0, len(seeds), args.workers):
        group = Parallel(n_jobs=args.workers)(
            delayed(replay_seed)(seed, frame, x, codes, cells, arms, batches)
            for seed in seeds[offset:offset + args.workers])
        all_rows.extend(row for part in group for row in part)
        atomic_csv(ROOT / args.output, pd.DataFrame(all_rows))
        atomic_json(cells.parent / "progress.json",
                    {"mode": args.mode, "completed_seeds": offset + len(group), "rows": len(all_rows)})
        print(json.dumps({"mode": args.mode, "completed_seeds": offset + len(group),
                          "rows": len(all_rows)}), flush=True)


if __name__ == "__main__":
    main()
