"""Decompose saved kernel and TabPFN ranking errors without model execution."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata

ROOT = Path(__file__).resolve().parents[1]
TAG = "ksite_saved_rank_diagnostic_20261110"
OUT = ROOT / "reports" / TAG
SOURCE = ROOT / "reports/spearman_sequence_research_20261109_r1"
CONFIG = ROOT / "configs/experiments/spearman_sequence_research_20261109_r1"
ARMS = ("P_B", "K_SITE", "K_SHARED")
POSITIONS = np.array([115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139])
FIELDS = ("distance", "coverage", "distance_coverage", "A_count_bin", "B_count_bin",
          "B_distance", "N_closer", "truth_band")
N_BOOT = 2000
SEED = 2026111001


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write(path, value):
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def corr(y, p):
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return np.nan
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def distance_bin(d):
    return np.select([d <= 1, d == 2, d == 3], ["1", "2", "3"], default="4+")


def coverage(a, b):
    return np.select([a & b, a & ~b, ~a & b], ["A+B", "A_only", "B_only"], default="neither")


def pair_row(task, seed, field, level, mask, loss, signs, truth_sign):
    chosen = loss[:, mask]
    gain = chosen[0] - chosen[1]
    return dict(task=task, seed=seed, field=field, level=str(level), events=int(mask.sum()),
                P_wrong=float(chosen[0].sum()), K_wrong=float(chosen[1].sum()),
                shared_wrong=float(chosen[2].sum()),
                fixed=float(np.maximum(gain, 0).sum()), broken=float(np.maximum(-gain, 0).sum()),
                both_wrong=int(((signs[0, mask] * truth_sign[mask] < 0) &
                                (signs[1, mask] * truth_sign[mask] < 0)).sum()))


def summarize_strata(queries, strata, seeds_by_task):
    results = []
    for task, all_task in queries.groupby("task", sort=False):
        seed_list = seeds_by_task[task]
        clusters = all_task.A.to_numpy() if task == "A_GROUP" else all_task.candidate_id.to_numpy()
        labels, codes = np.unique(clusters, return_inverse=True)
        rng = np.random.default_rng(SEED + ["OLD", "NEW", "A_GROUP"].index(task))
        weights = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=N_BOOT)
        total_loss = all_task.loss_P_B.sum() / len(seed_list)
        for field in FIELDS:
            for level, group in all_task.groupby(field, sort=True):
                mask = all_task[field].eq(level).to_numpy()
                by_seed = strata.loc[(strata.task == task) & (strata.field == field) & (strata.level == level)]
                contribution = np.bincount(codes[mask], weights=group.gain_K, minlength=len(labels))
                draws = weights @ contribution / len(seed_list)
                ci = np.quantile(draws, [.025, .975])
                common = by_seed[by_seed.rows >= 20]
                diffs = common.sp_K_SITE.to_numpy() - common.sp_P_B.to_numpy()
                seed_contrib = by_seed.set_index("seed").gain_K.reindex(seed_list, fill_value=0)
                results.append(dict(task=task, field=field, level=level,
                    appearances=len(group), unique_sequences=group.candidate_id.nunique(),
                    appearance_fraction=len(group) / len(all_task), contributing_splits=len(by_seed),
                    min_rows_per_present_split=int(by_seed.rows.min()), mean_rows_per_split=len(group) / len(seed_list),
                    valid_within_sp_splits=len(common),
                    within_sp_P_B=common.sp_P_B.mean(), within_sp_K_SITE=common.sp_K_SITE.mean(),
                    within_sp_K_SHARED=common.sp_K_SHARED.mean(), within_sp_delta=diffs.mean() if len(diffs) else None,
                    within_sp_wins=int((diffs > 1e-12).sum()), within_sp_losses=int((diffs < -1e-12).sum()),
                    contribution_K=float(seed_contrib.mean()), contribution_cluster_low=ci[0], contribution_cluster_high=ci[1],
                    positive_contribution_splits=int((seed_contrib > 1e-12).sum()),
                    contribution_K_vs_SHARED=group.gain_K_shared.sum() / len(seed_list),
                    P_rank_loss=group.loss_P_B.sum() / len(seed_list),
                    K_rank_loss=group.loss_K_SITE.sum() / len(seed_list),
                    P_rank_loss_share=group.loss_P_B.sum() / len(seed_list) / total_loss,
                    mean_abs_rank_error_P=group.abs_rank_error_P_B.mean(),
                    mean_abs_rank_error_K=group.abs_rank_error_K_SITE.mean(),
                    gross_rank_gain=group.gain_K.clip(lower=0).sum() / len(seed_list),
                    gross_rank_loss=-group.gain_K.clip(upper=0).sum() / len(seed_list),
                    K_lower_rank_loss_fraction=group.gain_K.gt(0).mean(),
                    cluster_unit="A_fragment" if task == "A_GROUP" else "unique_sequence"))
    return pd.DataFrame(results)


def main():
    started, cpu_started = time.perf_counter(), time.process_time()
    OUT.mkdir(parents=True, exist_ok=False)
    write(OUT / "analysis_contract.json", dict(
        source_task=SOURCE.name, analysis="post_hoc_saved_predictions_only", arms=ARMS,
        phases=["development"], tasks=["OLD", "NEW", "A_GROUP"], splits_per_task=30,
        distance="Hamming distance at the 12 design sites to the exact saved training set",
        coverage="exact A and B fragments present in training, possibly in different rows",
        bins=list(FIELDS), minimum_within_stratum_rows=20,
        rank_contribution="0.5*((rank_y_unit-rank_P_unit)^2-(rank_y_unit-rank_K_unit)^2)",
        cluster_bootstrap=dict(draws=N_BOOT, seed=SEED, unit_OLD_NEW="sequence", unit_A_GROUP="A_fragment",
            scope="fixed original ranks and fitted predictions; descriptive contribution interval, not refitted generalization CI"),
        pair_groups=["training_distance", "B_coverage", "fragment_relation", "pair_hamming", "truth_gap_training_sd"],
        persistence="pair co-tested >=3 times, strictly wrong >=80%; >=5 sensitivity also reported",
        new_fit=0, new_predict=0, new_measurement=0, R_labels_read=False,
        purpose_of_checks="stop on misaligned saved samples or nonadditive rank and pair decompositions"))
    active = read(ROOT / "data/active_dataset.json")
    assert active["dataset_id"] == "fad_latest_20261021"
    registry = pd.read_csv(ROOT / "data/registry.csv")
    assert registry.loc[registry.dataset_id.eq(active["dataset_id"]), "source_path"].item() == active["path"]
    d0 = pd.read_csv(ROOT / active["path"], usecols=["candidate_id", "Sequence", "gbsa"], float_precision="round_trip")
    new = pd.read_csv(ROOT / "data/experiments/real_label_gain_20261109/N.csv",
                      usecols=["candidate_id", "Sequence", "gbsa"], float_precision="round_trip").sort_values("candidate_id")
    data = pd.concat([d0.assign(source="D0"), new.assign(source="N")], ignore_index=True)
    assert len(d0) == 2004 and len(new) == 900 and data.Sequence.is_unique and data.candidate_id.is_unique
    assert data.Sequence.str.len().eq(149).all()
    data["A"] = data.Sequence.str.slice(114, 119)
    data["B"] = data.Sequence.str.slice(132, 139)
    letters = np.array([list(s) for s in data.Sequence], dtype="U1")[:, POSITIONS - 1]
    assert np.isin(letters, list("ACGU")).all()
    ids, truth_all, a, b = (data[k].to_numpy() for k in ("candidate_id", "gbsa", "A", "B"))
    count = len(data)
    distances = np.zeros((count, count), dtype=np.uint8)
    bd = np.zeros_like(distances)
    for site in range(12):
        delta = letters[:, site, None] != letters[None, :, site]
        distances += delta
        if site >= 5:
            bd += delta
    specs = read(CONFIG / "splits.json")["development"]
    stored = pd.read_csv(SOURCE / "development_metrics.csv").set_index(["task", "seed", "arm"])
    rows, strata, pairs, seeds, kernels, persist_summaries, files = [], [], [], [], [], [], []
    seeds_by_task = {task: [s["seed"] for s in specs if s["task"] == task] for task in ("OLD", "NEW", "A_GROUP")}
    for task, seed_list in seeds_by_task.items():
        counts = {key: np.zeros(count * count, dtype=np.uint8) for key in
                  ("n", "P_wrong", "K_wrong", "both_wrong", "fixed", "broken", "supported", "supported_both_wrong")}
        for spec in [s for s in specs if s["task"] == task]:
            seed = spec["seed"]
            tr, te = np.asarray(spec["train"]), np.asarray(spec["test"])
            assert not np.intersect1d(tr, te).size
            predictions = []
            for arm in ARMS:
                folder = SOURCE / "units/development" / task / str(seed) / arm
                path = folder / "predictions.npz"
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["train"], tr) and np.array_equal(saved["test"], te)
                    assert np.array_equal(saved["test_ids"], ids[te])
                    assert np.allclose(saved["truth"], truth_all[te], rtol=0, atol=1e-12)
                    predictions.append(saved["prediction"].copy())
                files.append(str(path.relative_to(ROOT)).replace("\\", "/"))
            pred = np.asarray(predictions)
            assert np.isfinite(pred).all()
            truth = truth_all[te]
            ry = rankdata(truth)
            rp = np.asarray([rankdata(p) for p in pred])
            uy = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
            up = rp - rp.mean(axis=1)[:, None]
            up /= np.linalg.norm(up, axis=1)[:, None]
            losses = .5 * (up - uy) ** 2
            sp = np.asarray([corr(truth, p) for p in pred])
            for k, arm in enumerate(ARMS):
                assert abs(sp[k] - stored.loc[(task, seed, arm), "spearman"]) < 1e-12
                assert abs(losses[k].sum() - (1 - sp[k])) < 1e-12
            gain, gain_shared = losses[0] - losses[1], losses[2] - losses[1]
            d = distances[te][:, tr].min(axis=1)
            ac = pd.Series(a[tr]).value_counts().reindex(a[te], fill_value=0).to_numpy()
            bc = pd.Series(b[tr]).value_counts().reindex(b[te], fill_value=0).to_numpy()
            cover = coverage(ac > 0, bc > 0)
            if task == "A_GROUP":
                assert np.all(ac == 0)
            oldtr, newtr = tr[tr < 2004], tr[tr >= 2004]
            d_old, d_new = distances[te][:, oldtr].min(1), distances[te][:, newtr].min(1)
            q = pd.DataFrame(dict(task=task, seed=seed, index=te, candidate_id=ids[te], A=a[te], B=b[te], truth=truth,
                n_test=len(te), d_train=d, A_count=ac, B_count=bc,
                distance=distance_bin(d), coverage=cover,
                A_count_bin=np.select([ac == 0, ac < 10, ac < 50], ["0", "1-9", "10-49"], default="50+"),
                B_count_bin=np.select([bc == 0, bc == 1], ["0", "1"], default="2+"),
                B_distance=distance_bin(bd[te][:, tr].min(1)),
                N_closer=np.select([d_new < d_old, d_new == d_old], ["closer", "equal"], default="farther"),
                truth_band=np.select([ry <= .1 * len(te), ry <= .5 * len(te), ry <= .9 * len(te)],
                                     ["best10", "10-50", "50-90"], default="worst10"),
                gain_K=gain, gain_K_shared=gain_shared))
            q["B_distance"] = np.where(bd[te][:, tr].min(1) == 0, "0", q.B_distance)
            q["distance_coverage"] = q.distance + "|" + q.coverage
            for k, arm in enumerate(ARMS):
                q["prediction_" + arm] = pred[k]
                q["loss_" + arm] = losses[k]
                q["signed_rank_error_" + arm] = (rp[k] - ry) / (len(te) - 1)
                q["abs_rank_error_" + arm] = abs(rp[k] - ry) / (len(te) - 1)
            for field in FIELDS:
                for level, subset in q.groupby(field):
                    result = dict(task=task, seed=seed, field=field, level=level, rows=len(subset),
                                  gain_K=subset.gain_K.sum(), gain_K_shared=subset.gain_K_shared.sum())
                    for arm in ARMS:
                        result["sp_" + arm] = corr(subset.truth, subset["prediction_" + arm]) if len(subset) >= 20 else None
                    strata.append(result)
            i, j = np.triu_indices(len(te), 1)
            truth_sign = np.sign(truth[i] - truth[j])
            valid = truth_sign != 0
            tied_truths = int((~valid).sum())
            i, j, truth_sign = i[valid], j[valid], truth_sign[valid]
            signs = np.sign(pred[:, i] - pred[:, j])
            pair_loss = (1 - signs * truth_sign) / 2
            pair_fields = dict(all=np.full(len(i), "all"),
                training_distance=np.select([(d[i] <= 2) & (d[j] <= 2), (d[i] >= 3) & (d[j] >= 3)],
                                             ["both_near2", "both_far3+"], default="mixed"),
                B_coverage=np.select([(bc[i] > 0) & (bc[j] > 0), (bc[i] == 0) & (bc[j] == 0)],
                                     ["both_seen", "both_unseen"], default="one_seen"),
                fragment_relation=np.select([a[te[i]] == a[te[j]], b[te[i]] == b[te[j]]],
                                            ["same_A", "same_B"], default="different_AB"),
                pair_hamming=distance_bin(distances[te[i], te[j]]),
                truth_gap_training_sd=np.select([abs(truth[i] - truth[j]) <= .25 * truth_all[tr].std(),
                                                  abs(truth[i] - truth[j]) <= .75 * truth_all[tr].std()],
                                                ["0-.25sd", ".25-.75sd"], default=">.75sd"))
            for field, labels in pair_fields.items():
                for level in np.unique(labels):
                    pairs.append(pair_row(task, seed, field, level, labels == level, pair_loss, signs, truth_sign))
            global_pairs = pair_row(task, seed, "all", "all", np.ones(len(i), dtype=bool), pair_loss, signs, truth_sign)
            seeds.append(dict(task=task, seed=seed, n_test=len(te), true_ties=tied_truths,
                              **{f"sp_{arm}": sp[k] for k, arm in enumerate(ARMS)},
                              gain_K=gain.sum(), gain_K_shared=gain_shared.sum(),
                              **{k: v for k, v in global_pairs.items() if k not in ("task", "seed", "field", "level")}))
            pi, pj = np.minimum(te[i], te[j]), np.maximum(te[i], te[j])
            key = pi * count + pj
            pw, kw = signs[0] * truth_sign < 0, signs[1] * truth_sign < 0
            supported = (d[i] <= 2) & (d[j] <= 2) & (ac[i] > 0) & (ac[j] > 0)
            updates = dict(n=np.ones(len(i), dtype=bool), P_wrong=pw, K_wrong=kw, both_wrong=pw & kw,
                           fixed=pw & (signs[1] * truth_sign > 0), broken=kw & (signs[0] * truth_sign > 0),
                           supported=supported, supported_both_wrong=supported & pw & kw)
            for field, values in updates.items():
                counts[field][key] += values.astype(np.uint8)
            for k, arm in enumerate(ARMS[:2]):
                endpoint_loss = np.bincount(np.r_[i, j], weights=np.r_[pair_loss[k], pair_loss[k]], minlength=len(te))
                q["pair_error_rate_" + arm] = endpoint_loss / (len(te) - 1)
            rows.append(q)
            kernel = read(SOURCE / "units/development" / task / str(seed) / "K_SITE/kernel.json")
            for pos, factor in zip(POSITIONS, kernel["q"]):
                kernels.append(dict(task=task, seed=seed, position=int(pos), correlation_factor=factor,
                                    variance=kernel["variance"], noise=kernel["noise"]))
        keys = np.flatnonzero(counts["n"] >= 3)
        left, right = keys // count, keys % count
        p = pd.DataFrame(dict(task=task, id_left=ids[left], id_right=ids[right],
                              A_left=a[left], A_right=a[right], B_left=b[left], B_right=b[right],
                              truth_gap=abs(truth_all[left] - truth_all[right]), pair_distance=distances[left, right],
                              **{k: v[keys] for k, v in counts.items()}))
        for field in ("P_wrong", "K_wrong", "both_wrong", "fixed", "broken", "supported"):
            p[field + "_rate"] = p[field] / p.n
        p.to_csv(OUT / f"repeated_pairs_{task}.csv.gz", index=False, compression="gzip")
        stable = p.n.ge(5)
        both = p.both_wrong_rate.ge(.8)
        corrected = p.P_wrong_rate.ge(.8) & p.K_wrong_rate.le(.2)
        damaged = p.K_wrong_rate.ge(.8) & p.P_wrong_rate.le(.2)
        for name, chosen in (("both_wrong", both), ("K_repairs", corrected), ("K_breaks", damaged)):
            # Existing labelled pairs only; this is not a measurement submission list.
            evidence = p[chosen & stable].sort_values(["truth_gap", "n"], ascending=False).head(30)
            evidence.to_csv(OUT / f"examples_{task}_{name}.csv", index=False)
        persist_summaries.append(dict(task=task, unique_pairs_seen=int((counts["n"] > 0).sum()),
            pairs_at_least3=len(p), persistent_both3=int(both.sum()), persistent_repairs3=int(corrected.sum()),
            persistent_breaks3=int(damaged.sum()), pairs_at_least5=int(stable.sum()),
            persistent_both5=int((both & stable).sum()), persistent_repairs5=int((corrected & stable).sum()),
            persistent_breaks5=int((damaged & stable).sum()),
            persistent_both5_gap3=int((both & stable & p.truth_gap.ge(3)).sum()),
            persistent_both5_supported80_gap3=int((both & stable & p.truth_gap.ge(3) & p.supported_rate.ge(.8)).sum())))
        print(f"saved ranking reconstruction {task}: {len(seed_list)} splits", flush=True)
    queries, strata, pairdf, seeddf = map(pd.DataFrame, (pd.concat(rows, ignore_index=True), strata, pairs, seeds))
    queries.to_csv(OUT / "query_rank_records.csv.gz", index=False, compression="gzip")
    strata.to_csv(OUT / "strata_per_split.csv", index=False)
    seeddf.to_csv(OUT / "per_split.csv", index=False)
    summary = summarize_strata(queries, strata, seeds_by_task)
    summary.to_csv(OUT / "strata_summary.csv", index=False)
    pairdf.to_csv(OUT / "pair_strata_per_split.csv", index=False)
    grouped = pairdf.groupby(["task", "field", "level"], as_index=False)[
        ["events", "P_wrong", "K_wrong", "shared_wrong", "fixed", "broken", "both_wrong"]].sum()
    for field in ("P_wrong", "K_wrong", "fixed", "broken", "both_wrong"):
        grouped[field + "_rate"] = grouped[field] / grouped.events
    grouped["net_improvement_pp"] = 100 * (grouped.fixed - grouped.broken) / grouped.events
    grouped.to_csv(OUT / "pair_strata_summary.csv", index=False)
    for (task, field), group in summary.groupby(["task", "field"]):
        expected = seeddf.loc[seeddf.task.eq(task), "gain_K"].mean()
        assert abs(group.contribution_K.sum() - expected) < 1e-12
    for (task, seed), group in pairdf.groupby(["task", "seed"]):
        expected = group.loc[group.field.eq("all")].iloc[0]
        assert abs(expected.fixed - expected.broken - (expected.P_wrong - expected.K_wrong)) < 1e-9
        for field, subgroup in group.groupby("field"):
            for key in ("events", "P_wrong", "K_wrong", "fixed", "broken"):
                assert abs(subgroup[key].sum() - expected[key]) < 1e-9
    byseq = queries.groupby(["task", "candidate_id", "A", "B"], as_index=False).agg(
        appearances=("seed", "size"), truth=("truth", "first"), gain_K=("gain_K", "sum"),
        gain_K_shared=("gain_K_shared", "sum"), mean_distance=("d_train", "mean"),
        mean_A_train_count=("A_count", "mean"), mean_B_train_count=("B_count", "mean"),
        P_rank_loss=("loss_P_B", "sum"), K_rank_loss=("loss_K_SITE", "sum"),
        P_signed_rank_error=("signed_rank_error_P_B", "mean"), K_signed_rank_error=("signed_rank_error_K_SITE", "mean"),
        P_pair_error_rate=("pair_error_rate_P_B", "mean"), K_pair_error_rate=("pair_error_rate_K_SITE", "mean"))
    byseq["gain_per_appearance"] = byseq.gain_K / byseq.appearances
    byseq.to_csv(OUT / "sequence_summary.csv", index=False)
    family = queries.groupby(["task", "A"], as_index=False).agg(appearances=("seed", "size"),
        unique_sequences=("candidate_id", "nunique"), gain_K=("gain_K", "sum"),
        P_rank_loss=("loss_P_B", "sum"), K_rank_loss=("loss_K_SITE", "sum"))
    family[["gain_K", "P_rank_loss", "K_rank_loss"]] /= 30
    family.to_csv(OUT / "A_family_contributions.csv", index=False)
    pd.DataFrame(kernels).to_csv(OUT / "kernel_site_factors.csv", index=False)
    pd.DataFrame(kernels).groupby(["task", "position"]).correlation_factor.agg(["mean", "min", "max", "std"]).to_csv(
        OUT / "kernel_site_factors_summary.csv")
    write(OUT / "persistent_pairs_summary.json", persist_summaries)
    totals = []
    for task, group in seeddf.groupby("task", sort=False):
        q = queries[queries.task.eq(task)]
        allpairs = grouped[(grouped.task == task) & (grouped.field == "all")].iloc[0].to_dict()
        totals.append(dict(task=task, splits=len(group), appearances=len(q), unique_sequences=q.candidate_id.nunique(),
            mean_sp={arm: group["sp_" + arm].mean() for arm in ARMS},
            gain_K=group.gain_K.mean(), gain_K_shared=group.gain_K_shared.mean(),
            common_pair_errors_fraction_of_P_errors=allpairs["both_wrong"] / allpairs["P_wrong"],
            prediction_spearman_mean=float(np.mean([corr(part.prediction_P_B, part.prediction_K_SITE)
                                                   for _, part in q.groupby("seed")])),
            pair_counts=allpairs))
    write(OUT / "summary.json", dict(status="COMPLETE_SAVED_PREDICTION_DIAGNOSTIC", source_task=SOURCE.name,
        created_beijing=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        source_prediction_files=len(files), queries=len(queries), tasks=totals,
        sp_gap_to_060_OLD=.6 - seeddf[seeddf.task.eq("OLD")].sp_P_B.mean(),
        required_fraction_rank_loss_reduction_OLD=(.6-seeddf[seeddf.task.eq("OLD")].sp_P_B.mean()) /
                                                  (1-seeddf[seeddf.task.eq("OLD")].sp_P_B.mean()),
        wall_seconds=time.perf_counter()-started, cpu_seconds=time.process_time()-cpu_started,
        new_fit=0, new_predict=0, new_measurement=0, R_labels_read=False,
        alignment_checks="PASS", additive_rank_checks="PASS", pair_partition_checks="PASS"))
    write(OUT / "source_files.json", files)
    print(json.dumps(read(OUT / "summary.json"), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
