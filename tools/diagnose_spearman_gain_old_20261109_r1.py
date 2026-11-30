"""Describe saved OLD rankings by training support and recurring pair errors."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/spearman_gain_20261109_r1"
ARMS = ("T_OLD", "T_B", "P_B")
SEEDS = range(32109001, 32109101)
POSITIONS = np.array([115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139]) - 1
N_D0 = 2004


def coverage(a, b):
    return np.select([a & b, a & ~b, ~a & b], ["A+B", "A_only", "B_only"], default="neither")


def distance_bin(d):
    return np.select([d <= 1, d == 2, d == 3, d == 4], ["0-1", "2", "3", "4"], default="5+")


def pair_stats(loss, mask):
    q = loss[:, mask]
    delta_b = q[0] - q[1]
    delta_p = q[1] - q[2]
    result = {"events": int(q.shape[1])}
    for k, arm in enumerate(ARMS):
        result["loss_" + arm] = float(q[k].sum() / 2)
    for label, delta in (("B", delta_b), ("P", delta_p)):
        result["fixed_" + label] = float(np.maximum(delta, 0).sum() / 2)
        result["broken_" + label] = float(np.maximum(-delta, 0).sum() / 2)
    return result


def add_rates(frame):
    for arm in ARMS:
        frame["inversion_pct_" + arm] = 100 * frame["loss_" + arm] / frame.events
    frame["net_B_pp"] = frame.inversion_pct_T_OLD - frame.inversion_pct_T_B
    frame["net_P_pp"] = frame.inversion_pct_T_B - frame.inversion_pct_P_B
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/spearman_gain_20261109_r1/old_rank_error_diagnostic")
    args = parser.parse_args()
    out = ROOT / args.output
    if out.exists():
        raise FileExistsError(f"Use an unused output directory: {out}")
    start = time.perf_counter()
    cpu_start = time.process_time()
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    assert active["dataset_id"] == "fad_latest_20261021"
    registry = pd.read_csv(ROOT / "data/registry.csv")
    assert (registry.dataset_id == active["dataset_id"]).sum() == 1
    registry_row = registry.loc[registry.dataset_id == active["dataset_id"]].iloc[0]
    assert registry_row.source_path == active["path"] and int(registry_row.rows) == N_D0
    identity = pd.read_csv(ROOT / "configs/experiments/spearman_gain_20261109_r1/row_identity.csv")
    identity = identity[identity.source.isin(["D0", "N"])].copy()
    assert np.array_equal(identity["index"], np.arange(2904))
    assert identity.iloc[:2004].source.eq("D0").all()
    assert identity.iloc[2004:].source.eq("N").all()
    data = pd.read_csv(ROOT / active["path"], usecols=["candidate_id", "Sequence", "gbsa"])
    new = pd.read_csv(ROOT / "data/experiments/real_label_gain_20261109/N.csv",
                      usecols=["candidate_id", "Sequence"]).sort_values("candidate_id")
    expected = pd.concat([data[["candidate_id", "Sequence"]], new], ignore_index=True)
    assert np.array_equal(identity[["candidate_id", "Sequence"]], expected)
    assert identity.Sequence.str.len().eq(149).all()
    assert identity.Sequence.is_unique and identity.candidate_id.is_unique
    letters = np.array([list(s) for s in identity.Sequence], dtype="U1")[:, POSITIONS]
    assert np.isin(letters, list("ACGU")).all()
    a_fragment = np.array(["".join(x[:5]) for x in letters])
    b_fragment = np.array(["".join(x[5:]) for x in letters])
    distance = np.zeros((N_D0, len(identity)), dtype=np.uint8)
    for site in range(12):
        distance += letters[:N_D0, site, None] != letters[None, :, site]
    nidx = np.arange(N_D0, 2904)
    d_new = distance[:, nidx].min(axis=1)
    ids = identity.candidate_id.to_numpy()
    truth_all = data.gbsa.to_numpy()
    saved_metrics = pd.read_csv(SOURCE / "confirmation_metrics.csv")
    saved_metrics = saved_metrics[saved_metrics.task.eq("OLD")].set_index(["seed", "arm"])
    count_names = ("n", "wrong_old", "wrong_b", "wrong_p", "tied_p",
                   "both_near2", "both_near3", "both_AB", "both_near3_AB",
                   "wrong_p_near3_AB", "corrected_b", "broken_b",
                   "corrected_p", "broken_p")
    pair_counts = {k: np.zeros(N_D0 * N_D0, dtype=np.uint8) for k in count_names}
    query_frames, seed_rows, grouped_pair_rows = [], [], []
    source_paths = []
    true_ties_total = 0
    for seed in SEEDS:
        records = {}
        for arm in ARMS:
            path = SOURCE / f"units/confirmation/OLD/{seed}/{arm}/predictions.npz"
            with np.load(path, allow_pickle=False) as z:
                records[arm] = {k: z[k].copy() for k in ("train", "test", "test_ids", "truth", "prediction")}
            source_paths.append(str(path.relative_to(ROOT)))
        old, augmented, pfn = (records[x] for x in ARMS)
        test, train0, trainb = old["test"], old["train"], augmented["train"]
        assert len(test) == 401 and len(train0) == 1603 and len(trainb) == 2503
        assert len(np.unique(test)) == 401 and len(np.unique(trainb)) == 2503
        assert not np.intersect1d(test, trainb).size
        assert np.array_equal(np.sort(np.r_[test, train0]), np.arange(N_D0))
        assert np.array_equal(trainb[:len(train0)], train0)
        assert np.array_equal(trainb[len(train0):], nidx)
        assert np.array_equal(pfn["train"], trainb)
        for arm, r in records.items():
            assert np.array_equal(r["test"], test) and np.array_equal(r["test_ids"], ids[test])
            assert np.array_equal(r["truth"], old["truth"])
            assert np.allclose(r["truth"], truth_all[test], rtol=0, atol=1e-12)
            assert np.isfinite(r["prediction"]).all()
        truth = old["truth"].astype(np.float64)
        prediction = np.stack([records[arm]["prediction"].astype(np.float64) for arm in ARMS])
        rank_y = rankdata(truth)
        rank_p = np.stack([rankdata(x) for x in prediction])
        zy = (rank_y - rank_y.mean()) / np.linalg.norm(rank_y - rank_y.mean())
        zp = (rank_p - rank_p.mean(axis=1)[:, None])
        zp /= np.linalg.norm(zp, axis=1)[:, None]
        rank_loss = (zp - zy) ** 2
        sp = np.array([pearsonr(rank_y, row).statistic for row in rank_p])
        for k, arm in enumerate(ARMS):
            assert abs(sp[k] - saved_metrics.loc[(seed, arm), "spearman"]) < 1e-12
        gain_b = 0.5 * (rank_loss[0] - rank_loss[1])
        gain_p = 0.5 * (rank_loss[1] - rank_loss[2])
        assert abs(gain_b.sum() - (sp[1] - sp[0])) < 1e-12
        assert abs(gain_p.sum() - (sp[2] - sp[1])) < 1e-12
        d0 = distance[test][:, train0].min(axis=1)
        dn = d_new[test]
        db = np.minimum(d0, dn)
        a0 = np.isin(a_fragment[test], a_fragment[train0])
        b0 = np.isin(b_fragment[test], b_fragment[train0])
        ab = np.isin(a_fragment[test], a_fragment[trainb])
        bb = np.isin(b_fragment[test], b_fragment[trainb])
        near_count = (distance[test][:, train0] <= 2).sum(axis=1)
        query = pd.DataFrame({
            "seed": seed, "index": test, "candidate_id": ids[test], "truth": truth,
            "A": a_fragment[test], "B": b_fragment[test],
            "d_old": d0, "d_N": dn, "d_augmented": db,
            "distance_old": distance_bin(d0), "distance_augmented": distance_bin(db),
            "N_nearest_relation": np.select([dn < d0, dn == d0], ["closer", "equal"], default="farther"),
            "coverage_old": coverage(a0, b0), "coverage_augmented": coverage(ab, bb),
            "coverage_gain": coverage(ab & ~a0, bb & ~b0),
            "old_neighbors_within_2": near_count,
            "density_old": np.select([near_count == 0, near_count == 1, near_count <= 4],
                                     ["0", "1", "2-4"], default="5+"),
            "support_old": np.where((d0 <= 3) & a0 & b0, "d<=3_AB", "other"),
            "support_augmented": np.where((db <= 3) & ab & bb, "d<=3_AB", "other"),
            "truth_band": np.select([rank_y <= 41, rank_y <= 200.5, rank_y <= 360],
                                    ["best10", "10-50", "50-90"], default="worst10"),
            "sp_gain_B": gain_b, "sp_gain_P": gain_p,
        })
        for k, arm in enumerate(ARMS):
            query["prediction_" + arm] = prediction[k]
            query["rank_error_pp_" + arm] = (rank_p[k] - rank_y) / 4
        left, right = np.triu_indices(401, k=1)
        gap = np.abs(truth[left] - truth[right])
        valid = gap > 0
        true_ties_total += int((~valid).sum())
        left, right, gap = left[valid], right[valid], gap[valid]
        true_sign = np.sign(truth[left] - truth[right])
        pred_sign = np.sign(prediction[:, left] - prediction[:, right])
        loss = (1 - pred_sign * true_sign).astype(np.int8)
        stats = pair_stats(loss, np.ones(len(left), dtype=bool))
        seed_rows.append({"seed": seed, **{"spearman_" + arm: sp[k] for k, arm in enumerate(ARMS)}, **stats})
        endpoints = np.r_[left, right]
        query["events"] = np.bincount(endpoints, minlength=401)
        for k, arm in enumerate(ARMS):
            query["loss_" + arm] = np.bincount(endpoints, weights=np.tile(loss[k] / 2, 2), minlength=401)
        for label, delta in (("B", loss[0] - loss[1]), ("P", loss[1] - loss[2])):
            query["fixed_" + label] = np.bincount(endpoints, weights=np.tile(np.maximum(delta, 0) / 2, 2), minlength=401)
            query["broken_" + label] = np.bincount(endpoints, weights=np.tile(np.maximum(-delta, 0) / 2, 2), minlength=401)
        query_frames.append(query)
        same_a = a_fragment[test[left]] == a_fragment[test[right]]
        same_b = b_fragment[test[left]] == b_fragment[test[right]]
        near3ab = (db <= 3) & ab & bb
        groupings = {
            "pair_fragment": coverage(same_a, same_b),
            "truth_gap": np.select([gap <= 1, gap <= 3, gap <= 6], ["0-1", "1-3", "3-6"], default="6+"),
            "pair_distance": distance_bin(distance[test[left], test[right]]),
            "supported_endpoints": (near3ab[left].astype(int) + near3ab[right].astype(int)).astype(str),
            "N_closer_endpoints": ((dn[left] < d0[left]).astype(int) + (dn[right] < d0[right]).astype(int)).astype(str),
        }
        for dimension, values in groupings.items():
            for group in np.unique(values):
                grouped_pair_rows.append({"seed": seed, "dimension": dimension, "group": group,
                                          **pair_stats(loss, values == group)})
        first = np.minimum(test[left], test[right])
        second = np.maximum(test[left], test[right])
        key = first * N_D0 + second
        assert len(np.unique(key)) == len(key)
        flags = {
            "n": np.ones(len(key), dtype=np.uint8),
            "wrong_old": loss[0] == 2, "wrong_b": loss[1] == 2, "wrong_p": loss[2] == 2,
            "tied_p": loss[2] == 1,
            "both_near2": (db[left] <= 2) & (db[right] <= 2),
            "both_near3": (db[left] <= 3) & (db[right] <= 3),
            "both_AB": (ab & bb)[left] & (ab & bb)[right],
            "both_near3_AB": near3ab[left] & near3ab[right],
            "wrong_p_near3_AB": near3ab[left] & near3ab[right] & (loss[2] == 2),
            "corrected_b": (loss[0] == 2) & (loss[1] == 0),
            "broken_b": (loss[0] == 0) & (loss[1] == 2),
            "corrected_p": (loss[1] == 2) & (loss[2] == 0),
            "broken_p": (loss[1] == 0) & (loss[2] == 2),
        }
        for name, values in flags.items():
            pair_counts[name][key] += values.astype(np.uint8)
        if (seed - 32109000) % 20 == 0:
            print(f"Read saved OLD splits: {seed - 32109000}/100", flush=True)
    queries = pd.concat(query_frames, ignore_index=True)
    seeds = add_rates(pd.DataFrame(seed_rows))
    numeric_counts = ["events", *["loss_" + x for x in ARMS], "fixed_B", "broken_B", "fixed_P", "broken_P"]
    group_rows, query_split_rows = [], []
    dimensions = ["distance_old", "distance_augmented", "N_nearest_relation", "coverage_old",
                  "coverage_augmented", "coverage_gain", "density_old", "support_old",
                  "support_augmented", "truth_band"]
    for dim in dimensions:
        for group, frame in queries.groupby(dim, sort=True):
            rec = {"dimension": dim, "group": group, "query_appearances": len(frame),
                   "unique_queries": frame["index"].nunique(), **frame[numeric_counts].sum().to_dict(),
                   "sp_contribution_B": frame.sp_gain_B.sum() / 100,
                   "sp_contribution_P": frame.sp_gain_P.sum() / 100}
            for arm in ARMS:
                rec["mean_abs_rank_error_pp_" + arm] = frame["rank_error_pp_" + arm].abs().mean()
            group_rows.append(rec)
        for (seed, group), frame in queries.groupby(["seed", dim], sort=True):
            query_split_rows.append({"seed": seed, "dimension": dim, "group": group,
                                     "query_appearances": len(frame),
                                     **frame[numeric_counts].sum().to_dict(),
                                     "sp_contribution_B": frame.sp_gain_B.sum(),
                                     "sp_contribution_P": frame.sp_gain_P.sum()})
    groups = add_rates(pd.DataFrame(group_rows))
    query_splits = add_rates(pd.DataFrame(query_split_rows))
    pair_split = add_rates(pd.DataFrame(grouped_pair_rows))
    pair_groups = add_rates(pair_split.groupby(["dimension", "group"], as_index=False)[numeric_counts].sum())
    for dim, frame in groups.groupby("dimension"):
        assert frame.query_appearances.sum() == 40100
        assert frame.events.sum() == 2 * seeds.events.sum()
        assert abs(frame.sp_contribution_B.sum() - (seeds.spearman_T_B - seeds.spearman_T_OLD).mean()) < 1e-12
        assert abs(frame.sp_contribution_P.sum() - (seeds.spearman_P_B - seeds.spearman_T_B).mean()) < 1e-12
    for dim, frame in pair_groups.groupby("dimension"):
        assert frame.events.sum() == seeds.events.sum()
        for arm in ARMS:
            assert frame["loss_" + arm].sum() == seeds["loss_" + arm].sum()
    observed = np.flatnonzero(pair_counts["n"])
    first, second = observed // N_D0, observed % N_D0
    ledger = {name: value[observed] for name, value in pair_counts.items()}
    counts = pd.DataFrame(ledger)
    counts.insert(0, "index_i", first)
    counts.insert(1, "index_j", second)
    counts["truth_gap"] = np.abs(truth_all[first] - truth_all[second])
    counts["pair_distance"] = distance[first, second]
    counts["fragment_relation"] = coverage(a_fragment[first] == a_fragment[second],
                                         b_fragment[first] == b_fragment[second])
    counts["persistent_P"] = (counts.n >= 5) & (counts.wrong_p / counts.n >= 0.8)
    persistent = counts[counts.persistent_P].copy()
    persistent.insert(2, "candidate_id_i", ids[persistent.index_i])
    persistent.insert(3, "candidate_id_j", ids[persistent.index_j])
    for suffix, indices in (("i", persistent.index_i), ("j", persistent.index_j)):
        persistent["A_" + suffix] = a_fragment[indices]
        persistent["B_" + suffix] = b_fragment[indices]
        persistent["truth_" + suffix] = truth_all[indices]
    persistent["wrong_rate_P"] = persistent.wrong_p / persistent.n
    persistent["supported_fraction"] = persistent.both_near3_AB / persistent.n
    persistent["all_three_persistent"] = ((persistent.wrong_old / persistent.n >= 0.8)
                                          & (persistent.wrong_b / persistent.n >= 0.8))
    persistent = persistent.sort_values(["n", "truth_gap", "wrong_rate_P"], ascending=[False, False, False])
    persistent_summary = []
    for threshold in (5, 8):
        eligible = counts[counts.n >= threshold]
        strata = {
            "all": np.ones(len(eligible), dtype=bool),
            "gap_gt3": eligible.truth_gap > 3,
            "gap_gt6": eligible.truth_gap > 6,
            "supported_80pct": eligible.both_near3_AB / eligible.n >= 0.8,
            "supported_80pct_gap_gt3": (eligible.both_near3_AB / eligible.n >= 0.8) & (eligible.truth_gap > 3),
            "not_supported_80pct": eligible.both_near3_AB / eligible.n < 0.8,
            "same_A": eligible.fragment_relation.eq("A_only"),
            "same_B": eligible.fragment_relation.eq("B_only"),
            "different_A_B": eligible.fragment_relation.eq("neither"),
        }
        for group, mask in strata.items():
            f = eligible.loc[mask]
            pers = f.wrong_p / f.n >= 0.8
            persistent_summary.append({"min_observations": threshold, "group": group,
                                       "eligible_pairs": len(f), "persistent_pairs": int(pers.sum()),
                                       "persistent_pct": float(100 * pers.mean()) if len(f) else None,
                                       "pair_observations": int(f.n.sum())})
    seq_summary = queries.groupby(["index", "candidate_id"], as_index=False).agg(
        appearances=("seed", "size"), mean_d_old=("d_old", "mean"), mean_d_augmented=("d_augmented", "mean"),
        events=("events", "sum"), loss_T_OLD=("loss_T_OLD", "sum"), loss_T_B=("loss_T_B", "sum"),
        loss_P_B=("loss_P_B", "sum"), fixed_B=("fixed_B", "sum"), broken_B=("broken_B", "sum"),
        fixed_P=("fixed_P", "sum"), broken_P=("broken_P", "sum"),
        sp_gain_B=("sp_gain_B", "sum"), sp_gain_P=("sp_gain_P", "sum"))
    seq_summary = add_rates(seq_summary)
    seq_summary["persistent_pair_incidence"] = np.bincount(
        np.r_[persistent.index_i, persistent.index_j], minlength=N_D0)[seq_summary["index"]]
    summary = {
        "status": "COMPLETE_SAVED_OLD_DIAGNOSTIC",
        "source_task": "spearman_gain_20261109_r1", "phase": "confirmation", "task": "OLD",
        "seeds": [32109001, 32109100], "split_count": 100, "prediction_files": 300,
        "query_appearances": len(queries), "unique_queries": int(queries["index"].nunique()),
        "unequal_truth_pair_observations": int(seeds.events.sum()), "excluded_true_ties": true_ties_total,
        "observed_unique_pairs": len(counts),
        "mean_spearman": {a: seeds["spearman_" + a].mean() for a in ARMS},
        "global_pairs": add_rates(pd.DataFrame([seeds[numeric_counts].sum()])).iloc[0].to_dict(),
        "paired_spearman_gain": {
            "T_B_minus_T_OLD": float((seeds.spearman_T_B - seeds.spearman_T_OLD).mean()),
            "P_B_minus_T_B": float((seeds.spearman_P_B - seeds.spearman_T_B).mean()),
        },
        "persistent_definition": "same unordered pair appears >=5 times and P_B strictly reverses >=80%",
        "persistent_pairs": len(persistent),
        "persistent_all_three": int(persistent.all_three_persistent.sum()),
        "persistent_gap_gt3": int(persistent.truth_gap.gt(3).sum()),
        "persistent_supported80_gap_gt3": int(((persistent.supported_fraction >= .8) & (persistent.truth_gap > 3)).sum()),
        "support_definition": "each query has train nearest distance <=3 and its exact A and B fragments both appear (possibly in different training rows)",
        "distance_definition": "12-site Hamming distance to actual training indices; no query-to-query distance used as training support",
        "sp_contribution_definition": "0.5 * (old squared standardized-rank error - new error), summed within stratum and divided by 100 splits",
        "source_paths": source_paths,
        "source_audit": "reports/spearman_gain_20261109_r1/independent_confirmation_review.json",
        "identity_and_metric_alignment": "PASS",
        "new_fits": 0, "new_predictions": 0, "new_measurements": 0, "R_truth_read": False,
        "CPU_seconds": time.process_time() - cpu_start, "analysis_wall_seconds": time.perf_counter() - start,
        "created_beijing": datetime.now(timezone(timedelta(hours=8))).isoformat(),
    }
    out.mkdir(parents=True)
    queries.to_csv(out / "query_diagnostics.csv", index=False, encoding="utf-8-sig")
    seeds.to_csv(out / "per_split_totals.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(out / "query_strata.csv", index=False, encoding="utf-8-sig")
    query_splits.to_csv(out / "query_strata_per_split.csv", index=False, encoding="utf-8-sig")
    pair_groups.to_csv(out / "pair_strata.csv", index=False, encoding="utf-8-sig")
    pair_split.to_csv(out / "pair_strata_per_split.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(persistent_summary).to_csv(out / "persistent_pair_summary.csv", index=False, encoding="utf-8-sig")
    persistent.to_csv(out / "persistent_pairs.csv.gz", index=False, compression="gzip", encoding="utf-8")
    persistent.head(100).to_csv(out / "persistent_examples.csv", index=False, encoding="utf-8-sig")
    seq_summary.to_csv(out / "sequence_error_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out / "pair_counts.npz", index_i=first, index_j=second, **ledger)
    summary["total_wall_seconds_including_output"] = time.perf_counter() - start
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "source_paths"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
