"""Independently reconstruct seventh-round splits, selections and metrics."""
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
RUNS = ROOT / "evidence/surrogate_round7_20261024/runs"
REPORTS = ROOT / "reports/surrogate_round7_20261024"
ARMS = ("A_random", "B_xgb_dynamic", "C_xgb_static", "D_rf_dynamic")


def order(values, indices):
    return np.lexsort((indices, np.round(values, 12)))


def same(actual, expected, label, atol=1e-8):
    if not np.isclose(float(actual), float(expected), rtol=1e-8, atol=atol):
        raise AssertionError(f"{label}: {actual} != {expected}")


def check_predictions(path, indices, ids, truth=None):
    table = pd.read_csv(path)
    assert table.canonical_index.tolist() == indices.tolist(), path
    assert table.candidate_id.tolist() == ids[indices].tolist(), path
    values = table.prediction.to_numpy(float)
    assert len(values) == len(indices) and np.isfinite(values).all(), path
    if truth is not None:
        assert np.allclose(table.truth.to_numpy(float), truth, atol=1e-10)
    return values


def holdout_metrics(truth, prediction, indices):
    k = int(np.ceil(.1 * len(indices)))
    t = order(truth, indices)
    p = order(prediction, indices)
    rho = 0.0 if np.ptp(prediction) < 1e-12 or np.ptp(truth) < 1e-12 else float(
        pearsonr(rankdata(truth), rankdata(prediction))[0])
    return {"spearman": rho,
            "top10_recall": len(set(t[:k]) & set(p[:k])) / k,
            "best10_regret": float(np.min(truth[p[:10]]) - np.min(truth)),
            "mae": float(np.mean(np.abs(truth - prediction))),
            "rmse": float(np.sqrt(np.mean(np.square(truth - prediction))))}


def audit(run_id: str):
    run = RUNS / run_id
    assert (run / "DONE").is_file()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    assert config["dataset_id"] == active["dataset_id"]
    assert manifest["canonical_data"]["registry_match"] is True
    assert manifest["canonical_data"]["sha256"].lower() == active["sha256"].lower()
    source = config["entrypoint"]
    assert source == "scripts/reproduction/surrogate_round7_feedback_20261024_v2.py"
    assert manifest["source_manifest"]["files"][source] == hashlib.sha256(
        (ROOT / source).read_bytes()).hexdigest()
    args = config["arguments"]
    frame = pd.read_csv(ROOT / args["data"])
    assert len(frame) == 2004 and frame.Sequence.is_unique and frame.Sequence.str.len().eq(149).all()
    y = frame.gbsa.to_numpy(float)
    ids = frame.candidate_id.to_numpy()
    motif = frame.Sequence.str[114:119].to_numpy()
    positions = (115,116,117,118,119,133,134,135,136,137,138,139)
    codes = np.array([["ACGU".index(s[p - 1]) for p in positions] for s in frame.Sequence],
                     dtype=np.uint8)
    metrics = pd.read_csv(run / "metrics.csv")
    arms = ("B_xgb_dynamic", "D_rf_dynamic") if args["mode"] == "confirmation" else ARMS
    assert len(metrics) == args["seeds"] * len(arms) * 5
    assert not metrics.duplicated(["seed", "arm", "batch"]).any()
    cells = run / "checkpoints/cells"
    checked_queries = checked_predictions = 0
    for seed in range(args["seed-start"], args["seed-start"] + args["seeds"]):
        train, holdout = train_test_split(np.arange(len(frame)), test_size=401,
                                          random_state=seed)
        ordered = np.random.default_rng(seed + 600000).permutation(train)
        initial, p0 = ordered[:200], ordered[200:]
        assert len(initial) == 200 and len(p0) == 1403 and not set(holdout) & set(p0)
        top_count = int(np.ceil(.1 * len(p0)))
        top = set(p0[order(y[p0], p0)[:top_count]])
        best = float(np.min(y[p0]))
        static = None
        if "C_xgb_static" in arms:
            initial_pred = check_predictions(cells / f"initial_{seed}_XGB_P12.csv", p0, ids)
            rank_file = cells / f"static_{seed}_C_xgb_static.csv"
            static_frame = pd.read_csv(rank_file)
            static = p0[order(initial_pred, p0)]
            assert static_frame.canonical_index.tolist() == static.tolist()
            assert static_frame.candidate_id.tolist() == ids[static].tolist()
            assert static_frame["rank"].tolist() == list(range(1, len(p0)+1))
            lookup = dict(zip(p0.tolist(), initial_pred.tolist()))
            assert np.allclose(static_frame.prediction, [lookup[i] for i in static])
            checked_predictions += 2
        for arm in arms:
            known = initial.copy()
            queried = np.empty(0, dtype=int)
            previous_next = None
            for batch in range(1, 6):
                stem = f"replay_{seed}_{arm}_{batch}"
                row_match = metrics[(metrics.seed == seed) & (metrics.arm == arm) &
                                    (metrics.batch == batch)]
                assert len(row_match) == 1
                row = row_match.iloc[0]
                checkpoint = json.loads((cells / (stem + ".json")).read_text(encoding="utf-8"))
                assert checkpoint["query_file"] == row.query_file
                pool = p0[~np.isin(p0, queried)]
                pred = None
                if arm == "C_xgb_static":
                    assert row.static_ranking_file == f"static_{seed}_C_xgb_static.csv"
                    assert row.selection_prediction_file == f"initial_{seed}_XGB_P12.csv"
                    pred = initial_pred
                elif arm in ("B_xgb_dynamic", "D_rf_dynamic"):
                    expected_file = (f"initial_{seed}_{'XGB_P12' if arm == 'B_xgb_dynamic' else 'RF_P'}.csv"
                                     if batch == 1 else previous_next)
                    assert row.selection_prediction_file == expected_file
                    pred = check_predictions(cells / expected_file, pool, ids)
                    checked_predictions += 1
                else:
                    assert pd.isna(row.selection_prediction_file)
                query = pd.read_csv(cells / row.query_file)
                chosen = query.canonical_index.to_numpy(int)
                assert len(chosen) == len(np.unique(chosen)) == 20
                assert set(chosen).issubset(set(pool))
                assert query.candidate_id.tolist() == ids[chosen].tolist()
                assert np.allclose(query.returned_gbsa, y[chosen], atol=1e-10)
                if arm == "A_random":
                    expected = np.random.default_rng(seed + 900000 + batch).choice(
                        pool, 20, replace=False)
                    assert query.prediction_at_selection.isna().all()
                elif arm == "C_xgb_static":
                    expected = static[20 * (batch - 1):20 * batch]
                    lookup = dict(zip(p0.tolist(), pred.tolist()))
                    assert np.allclose(query.prediction_at_selection,
                                       [lookup[i] for i in chosen], atol=1e-10)
                else:
                    expected = pool[order(pred, pool)[:20]]
                    lookup = dict(zip(pool.tolist(), pred.tolist()))
                    assert np.allclose(query.prediction_at_selection,
                                       [lookup[i] for i in chosen], atol=1e-10)
                assert np.array_equal(chosen, expected), stem
                distance = np.count_nonzero(codes[chosen, None, :] !=
                                            codes[known][None, :, :], axis=2).min(axis=1)
                assert np.array_equal(query.distance_to_known.to_numpy(int), distance)
                assert query.first_fragment.tolist() == motif[chosen].tolist()
                same(row.batch_mean_distance_to_known, np.mean(distance), stem)
                same(row.batch_min_distance_to_known, np.min(distance), stem)
                assert int(row.batch_distinct_first_fragments) == len(set(motif[chosen]))
                assert int(row.batch_novel_first_fragments) == len(set(motif[chosen]) - set(motif[known]))
                known = np.concatenate((known, chosen))
                queried = np.concatenate((queried, chosen))
                same(row.discovery_regret, np.min(y[queried]) - best, stem)
                same(row.cumulative_best_gbsa, np.min(y[known]), stem)
                same(row.pool_top10_recall, len(top & set(queried)) / top_count, stem)
                same(row.p0_best, best, stem)
                assert int(row.p0_top_count) == top_count
                assert int(row.n_initial) == 200 and int(row.n_known) == 200 + 20 * batch
                assert int(row.n_queried) == 20 * batch and int(row.n_pool_remaining) == 1403 - 20 * batch
                next_file = row.next_pool_prediction_file
                if arm in ("B_xgb_dynamic", "D_rf_dynamic") and batch < 5:
                    assert pd.notna(next_file)
                    next_pool = p0[~np.isin(p0, queried)]
                    check_predictions(cells / next_file, next_pool, ids)
                    previous_next = next_file
                    checked_predictions += 1
                else:
                    assert pd.isna(next_file)
                if batch == 5:
                    prediction = check_predictions(cells / row.final_holdout_prediction_file,
                                                   holdout, ids, y[holdout])
                    for key, value in holdout_metrics(y[holdout], prediction, holdout).items():
                        same(row["holdout_" + key], value, stem + "/" + key)
                    checked_predictions += 1
                else:
                    assert pd.isna(row.final_holdout_prediction_file)
                for part in ("selection", "feedback", "evaluation"):
                    for stage in ("preprocess", "fit", "predict"):
                        assert float(row[f"{part}_{stage}_seconds"]) >= 0
                expected_cost = float(row.policy_select_seconds) + sum(
                    float(row[f"{part}_{stage}_seconds"])
                    for part in ("selection", "feedback", "evaluation")
                    for stage in ("preprocess", "fit", "predict"))
                same(row.total_seconds, expected_cost, stem + "/cost")
                if arm in ("A_random", "C_xgb_static"):
                    assert float(row.feedback_fit_seconds) == 0
                else:
                    assert float(row.feedback_fit_seconds) > 0
                if batch < 5:
                    assert float(row.evaluation_fit_seconds) == 0
                else:
                    assert float(row.evaluation_fit_seconds) > 0
                checked_queries += 20
    REPORTS.mkdir(parents=True, exist_ok=True)
    unique_prediction_files = sum(
        1 for path in cells.glob("*.csv") if "_queries.csv" not in path.name)
    result = {"run_id": run_id, "status": "PASS", "seeds": args["seeds"],
              "arms": list(arms), "metric_rows": len(metrics),
              "queries_checked": checked_queries,
              "prediction_file_reads_checked": checked_predictions,
              "unique_prediction_files_checked": unique_prediction_files,
              "static_ranking_frozen": "C selection matched initial ranking positions in all batches",
              "final_holdout": "all arms used saved 300-label evaluation predictions and recomputed metrics"}
    (REPORTS / f"{run_id}_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    audit(parser.parse_args().run_id)
