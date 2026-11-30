"""Frozen low-label learning curves and finite-pool replay on the current table."""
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from scripts.reproduction.feature_round3_group_20261024 import atomic_csv, atomic_json, blocks_from_sequences
from scripts.reproduction.refresh_benchmark_20261021 import make_model, spearman
from scripts.reproduction.refresh_features_20261021 import POSITIONS

LEARNING_MODELS = ("XGB_P12", "RF_P", "CatBoost_PE", "RF_PKE")


def split_and_order(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train, holdout = train_test_split(np.arange(n), test_size=401, random_state=seed)
    ordered = np.random.default_rng(seed + 600000).permutation(train)
    return ordered, np.asarray(holdout), np.asarray(train)


def ordered_low(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.lexsort((indices, np.round(values, 12)))


def score(truth: np.ndarray, prediction: np.ndarray, indices: np.ndarray,
          energy: bool = True) -> dict:
    k = max(1, int(np.ceil(len(indices) * .1)))
    true_order = ordered_low(truth, indices)
    pred_order = ordered_low(prediction, indices)
    rho = 0.0 if np.ptp(truth) < 1e-12 or np.ptp(prediction) < 1e-12 else spearman(truth, prediction)
    result = {"spearman": rho,
              "top10_recall": len(set(true_order[:k]) & set(pred_order[:k])) / k,
              "best10_regret": float(np.min(truth[pred_order[:10]]) - np.min(truth))}
    if energy:
        result["mae"] = float(np.mean(np.abs(truth - prediction)))
        result["rmse"] = float(np.sqrt(np.mean(np.square(truth - prediction))))
    return result


def fit_predict(x: np.ndarray, y_train: np.ndarray, train: np.ndarray,
                targets: list[np.ndarray], model_name: str, seed: int) -> tuple[list[np.ndarray], dict]:
    t = time.perf_counter()
    varying = np.flatnonzero(np.ptp(x[train], axis=0) > 1e-10)
    assert len(varying)
    scaler = StandardScaler().fit(x[train][:, varying])
    x_train = scaler.transform(x[train][:, varying])
    prepared = [scaler.transform(x[idx][:, varying]) for idx in targets]
    prep = time.perf_counter() - t
    t = time.perf_counter()
    model = make_model(model_name, seed)
    model.fit(x_train, y_train)
    fit = time.perf_counter() - t
    t = time.perf_counter()
    predictions = [np.asarray(model.predict(part), dtype=float) for part in prepared]
    predict = time.perf_counter() - t
    assert all(np.isfinite(p).all() for p in predictions)
    return predictions, {"selected_feature_columns": len(varying),
                         "preprocess_seconds": prep, "fit_seconds": fit,
                         "predict_seconds": predict}


def feature_matrices(blocks: dict) -> dict:
    return {"XGB_P12": blocks["P12"], "RF_P": blocks["P"],
            "CatBoost_PE": np.concatenate((blocks["P"], blocks["E"]), axis=1),
            "RF_PKE": np.concatenate((blocks["P"], blocks["K"], blocks["E"]), axis=1)}


def model_for_recipe(recipe: str) -> str:
    return {"XGB_P12": "XGB", "RF_P": "RF", "CatBoost_PE": "CatBoost",
            "RF_PKE": "RF"}[recipe]


def select_batch(strategy: str, pool: np.ndarray, prediction: np.ndarray | None,
                 known: np.ndarray, codes: np.ndarray, seed: int,
                 batch: int, count: int = 20) -> np.ndarray:
    """Select using available candidate predictions and sequence codes only."""
    assert len(pool) >= count
    if strategy == "random":
        rng = np.random.default_rng(seed + 900000 + batch)
        return rng.choice(pool, size=count, replace=False).astype(int)
    assert prediction is not None and len(pool) == len(prediction)
    order = ordered_low(prediction, pool)
    if strategy == "greedy":
        return pool[order[:count]]
    assert strategy == "greedy_diverse"
    top = pool[order[:min(100, len(pool))]]
    pred_lookup = dict(zip(pool.tolist(), prediction.tolist()))
    min_dist = np.count_nonzero(codes[top, None, :] != codes[known][None, :, :], axis=2).min(axis=1)
    chosen = []
    available = np.ones(len(top), dtype=bool)
    for _ in range(count):
        candidates = np.flatnonzero(available)
        best = min(candidates, key=lambda j: (-int(min_dist[j]),
                                              round(float(pred_lookup[int(top[j])]), 12),
                                              int(top[j])))
        chosen.append(int(top[best]))
        available[best] = False
        min_dist = np.minimum(min_dist,
                              np.count_nonzero(codes[top] != codes[top[best]], axis=1))
    return np.asarray(chosen, dtype=int)


def prediction_table(indices: np.ndarray, ids: np.ndarray, prediction: np.ndarray,
                     truth: np.ndarray | None = None) -> pd.DataFrame:
    data = {"canonical_index": indices, "candidate_id": ids[indices],
            "prediction": prediction}
    if truth is not None:
        data["truth"] = truth
    return pd.DataFrame(data)


def learning_seed(seed: int, frame: pd.DataFrame, x: dict, cells: Path,
                  sizes: list[int]) -> list[dict]:
    cells.mkdir(parents=True, exist_ok=True)
    ordered, holdout, _ = split_and_order(len(frame), seed)
    y = frame.gbsa.to_numpy(dtype=float)
    ids = frame.candidate_id.to_numpy()
    rows = []
    for n in sizes:
        tr = ordered[:n]
        predictions = {}
        member_rows = []
        for recipe in LEARNING_MODELS + ("F_EQ",):
            stem = f"learning_{seed}_{n}_{recipe}"
            cell = cells / (stem + ".json")
            csv = cells / (stem + ".csv")
            if cell.exists():
                row = json.loads(cell.read_text(encoding="utf-8"))
                saved = pd.read_csv(csv)
                assert saved.canonical_index.tolist() == holdout.tolist()
                prediction = saved.prediction.to_numpy(float)
            else:
                if recipe == "F_EQ":
                    prediction = sum(rankdata(predictions[r]) for r in
                                     ("XGB_P12", "CatBoost_PE", "RF_PKE")) / (3 * len(holdout))
                    cost = {"preprocess_seconds": sum(r["preprocess_seconds"] for r in member_rows),
                            "fit_seconds": sum(r["fit_seconds"] for r in member_rows),
                            "predict_seconds": sum(r["predict_seconds"] for r in member_rows),
                            "selected_feature_columns": None}
                else:
                    result, cost = fit_predict(x[recipe], y[tr], tr, [holdout],
                                               model_for_recipe(recipe), seed)
                    prediction = result[0]
                    if recipe != "RF_P":
                        member_rows.append(cost)
                atomic_csv(csv, prediction_table(holdout, ids, prediction, y[holdout]))
                row = {"mode": "learning", "seed": seed, "n_train": n,
                       "recipe_id": recipe, "n_holdout": len(holdout),
                       "prediction_file": csv.name,
                       "score_unit": "normalized_rank" if recipe == "F_EQ" else "gbsa",
                       **cost, **score(y[holdout], prediction, holdout, recipe != "F_EQ")}
                atomic_json(cell, row)
            predictions[recipe] = prediction
            rows.append(row)
    return rows


def replay_seed(seed: int, frame: pd.DataFrame, x: dict, codes: np.ndarray,
                cells: Path, strategies: tuple[str, ...], batches: int = 5) -> list[dict]:
    cells.mkdir(parents=True, exist_ok=True)
    ordered, holdout, _ = split_and_order(len(frame), seed)
    initial, p0 = ordered[:200], ordered[200:]
    y = frame.gbsa.to_numpy(dtype=float)
    ids = frame.candidate_id.to_numpy()
    p0_top = set(p0[ordered_low(y[p0], p0)[:int(np.ceil(len(p0) * .1))]])
    p0_best = float(np.min(y[p0]))
    motif = frame.Sequence.str[114:119].to_numpy()
    rows = []
    for strategy in strategies:
        known = initial.copy()
        queried = np.empty(0, dtype=int)
        next_pool_prediction = None
        next_pool_file = None
        for batch in range(1, batches + 1):
            stem = f"replay_{seed}_{strategy}_{batch}"
            cell = cells / (stem + ".json")
            if cell.exists():
                row = json.loads(cell.read_text(encoding="utf-8"))
                chosen = pd.read_csv(cells / row["query_file"]).canonical_index.to_numpy(int)
                assert row["n_known"] == 200 + 20 * batch
                if row.get("next_pool_prediction_file"):
                    next_pool_file = row["next_pool_prediction_file"]
                    next_pool_prediction = pd.read_csv(cells / next_pool_file).prediction.to_numpy(float)
            else:
                pool = p0[~np.isin(p0, queried)]
                select_cost = {"preprocess_seconds": 0., "fit_seconds": 0.,
                               "predict_seconds": 0.}
                pool_pred = None
                pool_file = None
                if strategy != "random":
                    if batch == 1:
                        predictions, select_cost = fit_predict(
                            x["XGB_P12"], y[known], known, [pool], "XGB", seed)
                        pool_pred = predictions[0]
                        pool_file = stem + "_pool.csv"
                        atomic_csv(cells / pool_file, prediction_table(pool, ids, pool_pred))
                    else:
                        pool_pred = next_pool_prediction
                        pool_file = next_pool_file
                        assert pool_pred is not None and len(pool_pred) == len(pool)
                        assert pd.read_csv(cells / pool_file).canonical_index.tolist() == pool.tolist()
                policy_start = time.perf_counter()
                chosen = select_batch(strategy, pool, pool_pred, known, codes,
                                      seed, batch)
                policy_seconds = time.perf_counter() - policy_start
                assert len(chosen) == 20 and len(np.unique(chosen)) == 20
                before_distance = np.count_nonzero(codes[chosen, None, :] !=
                                                   codes[known][None, :, :], axis=2).min(axis=1)
                pred_lookup = (dict(zip(pool.tolist(), pool_pred.tolist()))
                               if pool_pred is not None else {})
                # The oracle returns labels only after the batch is fixed.
                returned = y[chosen]
                new_known = np.concatenate((known, chosen))
                new_queried = np.concatenate((queried, chosen))
                future_pool = p0[~np.isin(p0, new_queried)]
                targets = [holdout] + ([future_pool] if batch < batches and strategy != "random" else [])
                post, post_cost = fit_predict(x["XGB_P12"], y[new_known], new_known,
                                              targets, "XGB", seed)
                next_pool_prediction = post[1] if len(post) > 1 else None
                next_pool_file = stem + "_nextpool.csv" if next_pool_prediction is not None else None
                if next_pool_file:
                    atomic_csv(cells / next_pool_file,
                               prediction_table(future_pool, ids, next_pool_prediction))
                atomic_csv(cells / (stem + "_queries.csv"), pd.DataFrame({
                    "canonical_index": chosen, "candidate_id": ids[chosen],
                    "prediction_at_selection": [pred_lookup.get(int(j), np.nan) for j in chosen],
                    "returned_gbsa": returned, "distance_to_known": before_distance,
                    "first_fragment": motif[chosen]}))
                atomic_csv(cells / (stem + "_holdout.csv"),
                           prediction_table(holdout, ids, post[0], y[holdout]))
                row = {"mode": "replay", "seed": seed, "strategy": strategy,
                       "batch": batch, "n_initial": 200, "n_queried": 20 * batch,
                       "n_known": len(new_known), "n_pool_remaining": len(p0) - 20 * batch,
                       "p0_best": p0_best, "p0_top_count": len(p0_top),
                       "discovery_regret": float(np.min(y[new_queried]) - p0_best),
                       "cumulative_best_gbsa": float(np.min(y[new_known])),
                       "pool_top10_recall": len(p0_top & set(new_queried)) / len(p0_top),
                       "batch_mean_distance_to_known": float(np.mean(before_distance)),
                       "batch_min_distance_to_known": int(np.min(before_distance)),
                       "batch_distinct_first_fragments": len(set(motif[chosen])),
                       "batch_novel_first_fragments": len(set(motif[chosen]) - set(motif[known])),
                       "selection_preprocess_seconds": select_cost["preprocess_seconds"],
                       "selection_fit_seconds": select_cost["fit_seconds"],
                       "selection_predict_seconds": select_cost["predict_seconds"],
                       "policy_select_seconds": policy_seconds,
                       "post_preprocess_seconds": post_cost["preprocess_seconds"],
                       "post_fit_seconds": post_cost["fit_seconds"],
                       "post_predict_seconds": post_cost["predict_seconds"],
                       "total_seconds": policy_seconds + sum(
                           select_cost[k] + post_cost[k] for k in
                           ("preprocess_seconds", "fit_seconds", "predict_seconds")),
                       "pool_prediction_file": pool_file,
                       "next_pool_prediction_file": next_pool_file,
                       "query_file": stem + "_queries.csv",
                       "holdout_prediction_file": stem + "_holdout.csv",
                       **{"holdout_" + k: v for k, v in
                          score(y[holdout], post[0], holdout).items()}}
                atomic_json(cell, row)
            known = np.concatenate((known, chosen))
            queried = np.concatenate((queried, chosen))
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["learning", "replay", "confirmation"], required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--promoted", choices=["greedy", "greedy_diverse"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()
    plan = json.loads((ROOT / args.plan).read_text(encoding="utf-8"))
    assert args.data == plan["data"] and 1 <= args.workers <= plan["max_training_workers"]
    block = plan["seeds"]["conditional_confirmation" if args.mode == "confirmation" else "development"]
    assert {"start": args.seed_start, "count": args.seeds} == block or (
        args.smoke and {"start": args.seed_start, "count": args.seeds} == plan["seeds"]["smoke"])
    assert (args.promoted is not None) == (args.mode == "confirmation")
    frame = pd.read_csv(ROOT / args.data)
    assert len(frame) == 2004 and frame.Sequence.is_unique
    assert frame.Sequence.str.len().eq(149).all() and np.isfinite(frame.gbsa).all()
    reference = json.loads((ROOT / "data/latest_20261021/reference.json").read_text(encoding="utf-8"))
    assert reference["mutation_positions_1based"] == plan["design_positions_1based"] == POSITIONS
    blocks = blocks_from_sequences(frame.Sequence)
    x = feature_matrices(blocks)
    codes = np.array([["ACGU".index(seq[p - 1]) for p in POSITIONS]
                      for seq in frame.Sequence], dtype=np.uint8)
    cells = ROOT / args.log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    all_rows = []
    strategies = ("random", args.promoted) if args.mode == "confirmation" else tuple(plan["strategies"])
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    for offset in range(0, len(seeds), args.workers):
        if args.mode == "learning":
            batch = Parallel(n_jobs=args.workers)(
                delayed(learning_seed)(seed, frame, x, cells,
                                       plan["learning_sizes"][:1] if args.smoke else plan["learning_sizes"])
                for seed in seeds[offset:offset + args.workers])
        else:
            batch = Parallel(n_jobs=args.workers)(
                delayed(replay_seed)(seed, frame, x, codes, cells,
                                     strategies, 1 if args.smoke else 5)
                for seed in seeds[offset:offset + args.workers])
        all_rows.extend(row for group in batch for row in group)
        atomic_csv(ROOT / args.output, pd.DataFrame(all_rows))
        atomic_json(cells.parent / "progress.json",
                    {"mode": args.mode, "completed_seeds": offset + len(batch),
                     "rows": len(all_rows)})
        print(json.dumps({"mode": args.mode, "completed_seeds": offset + len(batch),
                          "rows": len(all_rows)}), flush=True)


if __name__ == "__main__":
    main()
