"""Apply the frozen paired, discovery and cost gates to round-two development."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
PLAN_DIR = ROOT / "configs/experiments/feature_round2_20261024"
EVIDENCE = ROOT / "evidence/feature_round2_20261024/runs"
AUDIT = ROOT / "reports/feature_round2_20261024"
RUN_IDS = {"random": "feature_round2_development_random_20261024",
           "motif": "feature_round2_development_motif_20261024"}
METRICS = ("spearman", "top10_recall", "best10_regret")


def ci(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all() and len(values) > 0
    rng = np.random.default_rng(31024)
    samples = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(samples, [.025, .975])]


def summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "ci95": ci(values),
            "wins": int(np.sum(values > 1e-12)),
            "ties": int(np.sum(np.abs(values) <= 1e-12)),
            "losses": int(np.sum(values < -1e-12))}


def audited_metrics(phase: str) -> tuple[Path, pd.DataFrame]:
    run_id = RUN_IDS[phase]
    path = AUDIT / f"{run_id}_prediction_audit.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "PASS" and record["prediction_files"] == 480
    run = EVIDENCE / run_id
    assert (run / "DONE").is_file()
    metrics = pd.read_csv(run / "metrics.csv")
    assert len(metrics) == 480 and metrics.groupby("recipe_id").seed.nunique().eq(30).all()
    return run, metrics


def score(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    count = max(1, int(np.ceil(len(truth) * .1)))
    actual = set(np.argsort(truth)[:count])
    proposed = set(np.argsort(prediction)[:count])
    return {"spearman": float(np.corrcoef(rankdata(truth), rankdata(prediction))[0, 1]),
            "top10_recall": len(actual & proposed) / count,
            "best10_regret": float(np.min(truth[np.argsort(prediction)[:10]]) - np.min(truth))}


def fused_prediction(run: Path, group: pd.DataFrame) -> pd.DataFrame:
    members = []
    for recipe_id in ("B02", "B03", "B04"):
        record = group.loc[group.recipe_id.eq(recipe_id)]
        assert len(record) == 1
        member = pd.read_csv(run / "checkpoints/cells" / record.iloc[0].prediction_file)
        member = member.sort_values("candidate_id").reset_index(drop=True)
        members.append(member)
    first = members[0]
    for member in members[1:]:
        assert first.candidate_id.equals(member.candidate_id)
        assert first.canonical_index.equals(member.canonical_index)
        assert first.min_train_hamming.equals(member.min_train_hamming)
        assert np.array_equal(first.truth.to_numpy(), member.truth.to_numpy())
    fusion = first[["canonical_index", "candidate_id", "truth", "min_train_hamming"]].copy()
    fusion["prediction"] = np.mean(
        [rankdata(member.prediction.to_numpy()) / len(member) for member in members], axis=0)
    return fusion


def strata_values(prediction: pd.DataFrame, seed: int, recipe_id: str, phase: str) -> list[dict]:
    out = []
    distance = prediction.min_train_hamming
    for band, mask in (("1", distance.eq(1)), ("2", distance.eq(2)),
                       ("3plus", distance.ge(3))):
        subset = prediction.loc[mask]
        record = {"phase": phase, "seed": seed, "recipe_id": recipe_id,
                  "distance_band": band, "n_test": len(subset)}
        if len(subset) >= 20 and subset.truth.nunique() > 2 and subset.prediction.nunique() > 1:
            record.update(score(subset.truth.to_numpy(), subset.prediction.to_numpy()))
        else:
            record.update({name: np.nan for name in METRICS})
        out.append(record)
    return out


def phase_tables(phase: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    run, metrics = audited_metrics(phase)
    fused = []
    strata = []
    for seed, group in metrics.groupby("seed", sort=True):
        fusion = fused_prediction(run, group)
        fused.append({"seed": seed, "phase": phase, "recipe_id": "FUSION", **score(
            fusion.truth.to_numpy(), fusion.prediction.to_numpy())})
        strata.extend(strata_values(fusion, seed, "FUSION", phase))
        for row in group.itertuples(index=False):
            prediction = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            strata.extend(strata_values(prediction, seed, row.recipe_id, phase))
    fused_frame = pd.DataFrame(fused)
    fused_frame.to_csv(AUDIT / f"{phase}_fusion_per_seed.csv", index=False)
    return metrics, fused_frame, pd.DataFrame(strata)


def compare(candidate: str, baseline: str, metrics: pd.DataFrame) -> dict:
    candidate_rows = metrics.loc[metrics.recipe_id.eq(candidate)].set_index("seed").sort_index()
    baseline_rows = metrics.loc[metrics.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert candidate_rows.index.equals(baseline_rows.index) and len(candidate_rows) == 30
    output = {"candidate": candidate, "baseline": baseline}
    for key in METRICS:
        difference = (baseline_rows[key].to_numpy() - candidate_rows[key].to_numpy()
                      if key == "best10_regret" else
                      candidate_rows[key].to_numpy() - baseline_rows[key].to_numpy())
        output[key] = summary(difference)
    return output


def development() -> None:
    plan = json.loads((PLAN_DIR / "frozen_plan.json").read_text(encoding="utf-8"))
    AUDIT.mkdir(parents=True, exist_ok=True)
    random, random_fusion, random_strata = phase_tables("random")
    motif, motif_fusion, motif_strata = phase_tables("motif")
    equivalence = []
    for phase, metrics in (("random", random), ("motif", motif)):
        run = EVIDENCE / RUN_IDS[phase]
        for full, compact in (("B02", "F01"), ("B01", "F02")):
            equal = 0
            for _, group in metrics.groupby("seed"):
                files = {row.recipe_id: row.prediction_file for row in group.itertuples(index=False)}
                a = pd.read_csv(run / "checkpoints/cells" / files[full]).prediction.to_numpy()
                b = pd.read_csv(run / "checkpoints/cells" / files[compact]).prediction.to_numpy()
                equal += int(np.array_equal(a, b))
            equivalence.append({"phase": phase, "full": full, "compact": compact,
                                "exactly_equal_seeds": equal, "tested_seeds": 30})
    (AUDIT / "full_p_vs_p12_prediction_equivalence.json").write_text(
        json.dumps(equivalence, ensure_ascii=False, indent=2), encoding="utf-8")
    strata = pd.concat([random_strata, motif_strata], ignore_index=True)
    strata.to_csv(AUDIT / "distance_strata_per_seed.csv", index=False)
    stratum_summary = []
    for (phase, recipe_id, band), group in strata.groupby(
            ["phase", "recipe_id", "distance_band"], sort=True):
        record = {"phase": phase, "recipe_id": recipe_id, "distance_band": band,
                  "seeds": len(group), "mean_n_test": float(group.n_test.mean()),
                  "total_repeated_test_observations": int(group.n_test.sum()),
                  "evaluable_seeds": int(group.spearman.notna().sum())}
        for name in METRICS:
            observed = group[name].dropna().to_numpy()
            record[f"mean_{name}"] = float(observed.mean()) if len(observed) else np.nan
        stratum_summary.append(record)
    pd.DataFrame(stratum_summary).to_csv(AUDIT / "distance_strata_summary.csv", index=False)
    means = []
    for phase, metrics, fusion in (("random", random, random_fusion),
                                   ("motif", motif, motif_fusion)):
        compact = pd.concat([metrics[["seed", "recipe_id", *METRICS]], fusion], ignore_index=True)
        for recipe_id, group in compact.groupby("recipe_id", sort=True):
            means.append({"phase": phase, "recipe_id": recipe_id,
                          **{f"mean_{key}": float(group[key].mean()) for key in METRICS}})
    means_frame = pd.DataFrame(means)
    means_frame.to_csv(AUDIT / "development_metric_means.csv", index=False)

    contrasts = []
    for route in ("primary_ranking_contrasts", "cost_route_contrasts"):
        for pair in plan[route]:
            candidate, baseline = pair.split(":")
            contrasts.append({"route": route, "pair": pair,
                              "random": compare(candidate, baseline, random),
                              "motif": compare(candidate, baseline, motif)})
    for pair in ("F03:B03", "F05:F01", "F06:F01", "F09:F01",
                 "F10:B02", "F11:B02", "F12:F10", "F12:F11"):
        candidate, baseline = pair.split(":")
        contrasts.append({"route": "diagnostic", "pair": pair,
                          "random": compare(candidate, baseline, random),
                          "motif": compare(candidate, baseline, motif)})
    for phase, metrics, fusion in (("random", random, random_fusion),
                                   ("motif", motif, motif_fusion)):
        joined = pd.concat([metrics[["seed", "recipe_id", *METRICS]], fusion], ignore_index=True)
        for baseline in ("B01", "B02", "B03", "B04"):
            record = compare("FUSION", baseline, joined)
            contrasts.append({"route": "fixed_fusion", "pair": "FUSION:" + baseline,
                              phase: record})
    stratum_pairs = []
    for record in contrasts:
        candidate, baseline = record["pair"].split(":")
        for phase in ("random", "motif"):
            for band in ("1", "2", "3plus"):
                c = strata.loc[strata.phase.eq(phase) & strata.recipe_id.eq(candidate) &
                               strata.distance_band.eq(band)].set_index("seed")
                b = strata.loc[strata.phase.eq(phase) & strata.recipe_id.eq(baseline) &
                               strata.distance_band.eq(band)].set_index("seed")
                if c.empty or b.empty:
                    continue
                assert c.index.equals(b.index) and c.n_test.equals(b.n_test)
                row = {"route": record["route"], "pair": record["pair"],
                       "phase": phase, "distance_band": band,
                       "mean_n_test": float(c.n_test.mean())}
                for name in METRICS:
                    paired = (b[name] - c[name] if name == "best10_regret" else c[name] - b[name]).dropna()
                    row[f"paired_{name}"] = float(paired.mean()) if len(paired) else np.nan
                    row[f"evaluable_seeds_{name}"] = len(paired)
                stratum_pairs.append(row)
    pd.DataFrame(stratum_pairs).to_csv(AUDIT / "distance_strata_paired.csv", index=False)

    cost = []
    for recipe_id, group in random.groupby("recipe_id", sort=True):
        latency = group.feature_assembly_seconds + group.predict_seconds
        cost.append({"recipe_id": recipe_id, "raw_feature_columns": int(group.raw_feature_columns.iloc[0]),
                     "median_selected_feature_columns": float(group.selected_feature_columns.median()),
                     "mean_raw_matrix_bytes": float(group.raw_matrix_bytes.mean()),
                     "median_feature_assembly_seconds": float(group.feature_assembly_seconds.median()),
                     "median_preprocess_seconds": float(group.preprocess_seconds.median()),
                     "median_fit_seconds": float(group.fit_seconds.median()),
                     "median_predict_seconds": float(group.predict_seconds.median()),
                     "median_assembly_plus_predict_seconds": float(latency.median()),
                     "median_total_seconds": float(group.total_seconds.median()),
                     "nupack_dependency": "N" if recipe_id in ("F08", "F09") else
                     "D" if recipe_id in ("F11", "F12") else "none"})
    costs_frame = pd.DataFrame(cost)
    costs_frame.to_csv(AUDIT / "development_cost.csv", index=False)
    recipe_frame = pd.DataFrame([
        {"recipe_id": recipe["id"], "model": recipe["model"],
         "blocks": "+".join(recipe["blocks"]), "question": recipe["question"],
         "feature_cost_tier": recipe["feature_cost_tier"]}
        for recipe in plan["recipes"]])
    random_means = means_frame.loc[means_frame.phase.eq("random")].drop(columns="phase")
    motif_means = means_frame.loc[means_frame.phase.eq("motif")].drop(columns="phase")
    random_means = random_means.rename(columns={f"mean_{name}": f"random_mean_{name}"
                                               for name in METRICS})
    motif_means = motif_means.rename(columns={f"mean_{name}": f"motif_mean_{name}"
                                             for name in METRICS})
    recipe_frame.merge(random_means, on="recipe_id", validate="one_to_one").merge(
        motif_means, on="recipe_id", validate="one_to_one").merge(
        costs_frame, on="recipe_id", validate="one_to_one").to_csv(
            AUDIT / "development_recipe_summary.csv", index=False)

    selected = []
    gate_rows = []
    for record in contrasts:
        if record["route"] in ("fixed_fusion", "diagnostic"):
            continue
        candidate, baseline = record["pair"].split(":")
        rand, mot = record["random"], record["motif"]
        if record["route"] == "primary_ranking_contrasts":
            gate = plan["ranking_gate"]
            passed = (rand["spearman"]["mean"] >= gate["mean_paired_spearman_at_least"]
                      and rand["spearman"]["ci95"][0] > gate["bootstrap_ci95_lower_above"]
                      and rand["spearman"]["wins"] / 30 >= gate["win_fraction_at_least"]
                      and rand["top10_recall"]["mean"] >= gate["random_top10_recall_delta_at_least"]
                      and rand["best10_regret"]["mean"] >= -gate["random_best10_regret_increase_at_most"]
                      and mot["spearman"]["mean"] >= gate["motif_spearman_delta_at_least"]
                      and mot["top10_recall"]["mean"] >= gate["motif_top10_recall_delta_at_least"]
                      and mot["best10_regret"]["mean"] >= -gate["motif_best10_regret_increase_at_most"])
            priority = rand["spearman"]["mean"]
            savings = None
        else:
            gate = plan["cost_gate"]
            c = random.loc[random.recipe_id.eq(candidate)].set_index("seed").sort_index()
            b = random.loc[random.recipe_id.eq(baseline)].set_index("seed").sort_index()
            assert c.index.equals(b.index)
            paired_ratio = ((c.feature_assembly_seconds + c.predict_seconds) /
                            (b.feature_assembly_seconds + b.predict_seconds)).to_numpy()
            savings = float(1 - np.median(paired_ratio))
            width = float(1 - c.raw_feature_columns.iloc[0] / b.raw_feature_columns.iloc[0])
            passed = (rand["spearman"]["ci95"][0] >= gate["random_spearman_ci95_lower_at_least"]
                      and rand["top10_recall"]["mean"] >= gate["random_top10_recall_delta_at_least"]
                      and rand["best10_regret"]["mean"] >= -gate["random_best10_regret_increase_at_most"]
                      and mot["spearman"]["mean"] >= gate["motif_spearman_delta_at_least"]
                      and mot["top10_recall"]["mean"] >= gate["motif_top10_recall_delta_at_least"]
                      and mot["best10_regret"]["mean"] >= -gate["motif_best10_regret_increase_at_most"]
                      and width >= gate["raw_feature_columns_reduction_at_least"]
                      and savings >= gate["measured_feature_assembly_plus_inference_reduction_at_least"])
            priority = savings
        gate_rows.append({"route": record["route"], "candidate": candidate, "baseline": baseline,
                          "passed": passed, "priority": priority, "width_reduction":
                          (float(1 - random.loc[random.recipe_id.eq(candidate), "raw_feature_columns"].iloc[0] /
                                 random.loc[random.recipe_id.eq(baseline), "raw_feature_columns"].iloc[0])
                           if record["route"] == "cost_route_contrasts" else None),
                          "speed_savings": savings})
    ranking = sorted((g for g in gate_rows if g["passed"] and g["route"] == "primary_ranking_contrasts"),
                     key=lambda g: (-g["priority"], g["candidate"]))
    cost_passes = sorted((g for g in gate_rows if g["passed"] and g["route"] == "cost_route_contrasts"),
                         key=lambda g: (-g["priority"], g["candidate"]))
    for entry in ranking + cost_passes:
        if entry["candidate"] not in {item["candidate"] for item in selected}:
            selected.append(entry)
        if len(selected) == plan["promotion"]["max_candidates"]:
            break
    promotion = {"selection_basis": "frozen_plan.json ranking and cost gates on audited development and motif runs",
                 "gates": gate_rows, "selected": selected}
    (AUDIT / "development_paired_and_promotion.json").write_text(
        json.dumps({"contrasts": contrasts, "promotion": promotion}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    if selected:
        match = [entry["baseline"] for entry in selected]
        recipe_ids = list(dict.fromkeys(["B01", "B02", "B03", "B04"] +
                                        [entry["candidate"] for entry in selected] + match))
        (PLAN_DIR / "confirmation_ids.json").write_text(
            json.dumps({"recipe_ids": recipe_ids, "promoted": selected}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        config = {"name": "feature_round2_confirmation", "dataset_id": plan["dataset_id"],
                  "status": "confirmation", "entrypoint": "scripts/reproduction/feature_round2_benchmark_20261024.py",
                  "supports_log_dir": True,
                  "arguments": {"plan": "configs/experiments/feature_round2_20261024/frozen_plan.json",
                                "data": plan["data"],
                                "recipe-ids-file": "configs/experiments/feature_round2_20261024/confirmation_ids.json",
                                "phase": "random", "seed-start": 32001, "seeds": 100, "workers": 6},
                  "acceptance": {"expect_marker": "DONE", "expect_exit_code": 0,
                                 "expected_rows": 100 * len(recipe_ids)}}
        (PLAN_DIR / "confirmation.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected, "development_rows": len(random),
                      "motif_rows": len(motif)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["development"])
    development()
