"""Recompute sixth-round split, prediction, query, and metric contracts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/surrogate_round6_20261024/runs"
REPORTS = ROOT / "reports/surrogate_round6_20261024"
MEMBERS = ("XGB_P12", "CatBoost_PE", "RF_PKE")


def same(actual, expected, name, atol=1e-8):
    if not np.isclose(float(actual), float(expected), atol=atol, rtol=1e-8):
        raise AssertionError(f"{name}: {actual} != {expected}")


def ordering(values, index):
    return np.lexsort((index, np.round(values, 12)))


def metrics(truth, prediction, index, energy=True):
    k = int(np.ceil(len(index) * .1))
    top_truth = set(ordering(truth, index)[:k])
    top_pred = set(ordering(prediction, index)[:k])
    rho = 0.0 if np.ptp(truth) < 1e-12 or np.ptp(prediction) < 1e-12 else float(
        pearsonr(rankdata(truth), rankdata(prediction))[0])
    result = {"spearman": rho, "top10_recall": len(top_truth & top_pred) / k,
              "best10_regret": float(np.min(truth[ordering(prediction, index)[:10]]) - np.min(truth))}
    if energy:
        result.update(mae=float(np.mean(np.abs(truth - prediction))),
                      rmse=float(np.sqrt(np.mean(np.square(truth - prediction)))))
    return result


def check_prediction(path, index, identifiers, truth=None):
    table = pd.read_csv(path)
    assert table.canonical_index.tolist() == index.tolist(), path
    assert table.candidate_id.tolist() == identifiers[index].tolist(), path
    prediction = table.prediction.to_numpy(float)
    assert prediction.shape == (len(index),) and np.isfinite(prediction).all()
    if truth is not None:
        assert np.allclose(table.truth.to_numpy(float), truth, atol=1e-10)
    return prediction


def diverse_reference(pool, prediction, known, codes):
    top = pool[ordering(prediction, pool)[:100]]
    lookup = dict(zip(pool.tolist(), prediction.tolist()))
    selected = []
    for _ in range(20):
        training = np.concatenate((known, np.asarray(selected, dtype=int)))
        remaining = [int(i) for i in top if i not in selected]
        best = min(remaining, key=lambda i: (
            -int(np.count_nonzero(codes[i] != codes[training], axis=1).min()),
            round(float(lookup[i]), 12), i))
        selected.append(best)
    return np.asarray(selected)


def audit(run_id: str):
    run = EVIDENCE / run_id
    assert (run / "DONE").is_file(), "run must be complete"
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    assert manifest["canonical_data"]["registry_match"] is True
    assert manifest["canonical_data"]["sha256"].lower() == active["sha256"].lower()
    assert config["dataset_id"] == active["dataset_id"]
    entrypoint = config["entrypoint"]
    assert manifest["source_manifest"]["files"][entrypoint] == hashlib.sha256(
        (ROOT / entrypoint).read_bytes()).hexdigest()
    args = config["arguments"]
    mode = args["mode"]
    frame = pd.read_csv(ROOT / args["data"])
    assert len(frame) == 2004 and frame.Sequence.is_unique and frame.Sequence.str.len().eq(149).all()
    y = frame.gbsa.to_numpy(float)
    ids = frame.candidate_id.to_numpy()
    codes = np.array([["ACGU".index(s[p - 1]) for p in
                       (115,116,117,118,119,133,134,135,136,137,138,139)]
                      for s in frame.Sequence], dtype=np.uint8)
    motif = frame.Sequence.str[114:119].to_numpy()
    rows = pd.read_csv(run / "metrics.csv").to_dict("records")
    cells = run / "checkpoints/cells"
    expected_rows = args["seeds"] * (5 if args.get("smoke") and mode == "learning" else
                                     3 if args.get("smoke") else
                                     25 if mode == "learning" else
                                     10 if mode == "confirmation" else 15)
    assert len(rows) == expected_rows
    checked_predictions = 0
    checked_queries = 0
    for seed in range(args["seed-start"], args["seed-start"] + args["seeds"]):
        train, holdout = train_test_split(np.arange(len(frame)), test_size=401, random_state=seed)
        ordered = np.random.default_rng(seed + 600000).permutation(train)
        if mode == "learning":
            sizes = [100] if args.get("smoke") else [100, 200, 400, 800, 1603]
            for size in sizes:
                predictions = {}
                for recipe in ("XGB_P12", "RF_P", "CatBoost_PE", "RF_PKE", "F_EQ"):
                    subset = [r for r in rows if int(r["seed"]) == seed and
                              int(r["n_train"]) == size and r["recipe_id"] == recipe]
                    assert len(subset) == 1
                    row = subset[0]
                    checkpoint = json.loads((cells / f"learning_{seed}_{size}_{recipe}.json").read_text())
                    assert checkpoint["prediction_file"] == row["prediction_file"]
                    p = check_prediction(cells / row["prediction_file"], holdout, ids, y[holdout])
                    if recipe == "F_EQ":
                        rebuilt = sum(rankdata(predictions[r]) for r in MEMBERS) / (3 * len(holdout))
                        assert np.allclose(p, rebuilt, atol=1e-12)
                        assert pd.isna(row.get("mae")) and pd.isna(row.get("rmse"))
                    predictions[recipe] = p
                    for key, value in metrics(y[holdout], p, holdout, recipe != "F_EQ").items():
                        same(row[key], value, f"{seed}/{size}/{recipe}/{key}")
                    assert int(row["n_holdout"]) == 401
                    checked_predictions += 1
        else:
            p0 = ordered[200:]
            initial = ordered[:200]
            top_count = int(np.ceil(.1 * len(p0)))
            p0_top = set(p0[ordering(y[p0], p0)[:top_count]])
            p0_best = float(np.min(y[p0]))
            strategies = ("random", args["promoted"]) if mode == "confirmation" else (
                "random", "greedy", "greedy_diverse")
            for strategy in strategies:
                known = initial.copy()
                queried = np.empty(0, dtype=int)
                for batch in range(1, 2 if args.get("smoke") else 6):
                    subset = [r for r in rows if int(r["seed"]) == seed and
                              r["strategy"] == strategy and int(r["batch"]) == batch]
                    assert len(subset) == 1
                    row = subset[0]
                    stem = f"replay_{seed}_{strategy}_{batch}"
                    checkpoint = json.loads((cells / (stem + ".json")).read_text())
                    assert checkpoint["query_file"] == row["query_file"]
                    pool = p0[~np.isin(p0, queried)]
                    p = (check_prediction(cells / row["pool_prediction_file"], pool, ids)
                         if pd.notna(row.get("pool_prediction_file")) else None)
                    queries = pd.read_csv(cells / row["query_file"])
                    chosen = queries.canonical_index.to_numpy(int)
                    assert len(chosen) == 20 and len(np.unique(chosen)) == 20
                    assert set(chosen).issubset(set(pool))
                    assert queries.candidate_id.tolist() == ids[chosen].tolist()
                    assert np.allclose(queries.returned_gbsa, y[chosen], atol=1e-10)
                    lookup = dict(zip(pool.tolist(), p.tolist())) if p is not None else {}
                    if p is not None:
                        assert np.allclose(queries.prediction_at_selection,
                                           [lookup[i] for i in chosen], atol=1e-10)
                    else:
                        assert queries.prediction_at_selection.isna().all()
                    distance = np.count_nonzero(codes[chosen, None, :] !=
                                                codes[known][None, :, :], axis=2).min(axis=1)
                    assert np.array_equal(queries.distance_to_known.to_numpy(int), distance)
                    assert queries.first_fragment.tolist() == motif[chosen].tolist()
                    if strategy == "random":
                        expected = np.random.default_rng(seed + 900000 + batch).choice(
                            pool, size=20, replace=False)
                    elif strategy == "greedy":
                        expected = pool[ordering(p, pool)[:20]]
                    else:
                        expected = diverse_reference(pool, p, known, codes)
                    assert np.array_equal(chosen, expected), stem
                    known = np.concatenate((known, chosen))
                    queried = np.concatenate((queried, chosen))
                    hold_pred = check_prediction(cells / row["holdout_prediction_file"],
                                                 holdout, ids, y[holdout])
                    for key, value in metrics(y[holdout], hold_pred, holdout).items():
                        same(row["holdout_" + key], value, stem + "/holdout_" + key)
                    same(row["discovery_regret"], np.min(y[queried]) - p0_best, stem)
                    same(row["cumulative_best_gbsa"], np.min(y[known]), stem)
                    same(row["pool_top10_recall"], len(p0_top & set(queried)) / top_count, stem)
                    assert int(row["n_initial"]) == 200
                    assert int(row["n_queried"]) == 20 * batch
                    assert int(row["n_known"]) == 200 + 20 * batch
                    assert int(row["n_pool_remaining"]) == 1403 - 20 * batch
                    assert int(row["p0_top_count"]) == 141
                    checked_predictions += 1 + int(p is not None)
                    checked_queries += 20
    REPORTS.mkdir(parents=True, exist_ok=True)
    result = {"run_id": run_id, "status": "PASS", "mode": mode,
              "seeds": args["seeds"], "metric_rows": len(rows),
              "prediction_files_checked": checked_predictions,
              "queries_checked": checked_queries}
    destination = REPORTS / f"{run_id}_audit.json"
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    audit(parser.parse_args().run_id)
