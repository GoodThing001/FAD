"""Build audited tables and figures for the 149nt dataset report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/refresh_20261021"
AUDITS = ROOT / "reports/dataset_refresh_20261021"
OUT = AUDITS / "final_20261024"
KEY = ["model", "features", "selector", "target"]


def audited(run_id: str, audit_name: str | None = None, status: str = "PASS") -> pd.DataFrame:
    report = AUDITS / (audit_name or f"{run_id}_prediction_audit.json")
    record = json.loads(report.read_text(encoding="utf-8"))
    assert record["status"] == status, report
    run = EVIDENCE / "runs" / run_id
    assert (run / "DONE").is_file(), run
    metrics = pd.read_csv(run / "metrics.csv")
    assert len(metrics) == record["prediction_files"], run_id
    return metrics


def ci(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(21021)
    sample = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(sample, [.025, .975])]


def recipe_label(recipe: dict | tuple) -> str:
    if isinstance(recipe, dict):
        return "/".join(str(recipe[k]) for k in KEY)
    return "/".join(str(v) for v in recipe)


def fit_report() -> dict:
    sequence = audited("refresh20261021_sequence")
    structure = audited("refresh20261023_structure_parallel_merged")
    selection_report = json.loads((AUDITS / "selection_3080_prediction_audit.json").read_text(encoding="utf-8"))
    assert selection_report["status"] == "PASS_WITH_UNDEFINED_SPEARMAN"
    selection = pd.read_csv(EVIDENCE / "3080/runs/refresh20261021_selection_3080_serial/metrics.csv")
    assert len(selection) == 1080 and selection.spearman.isna().sum() == 60
    selection = selection.copy()
    selection.loc[selection.spearman.isna(), "spearman"] = 0.0
    development = pd.concat([sequence, structure, selection], ignore_index=True)
    assert len(development) == 8520
    development = development.drop_duplicates(["seed"] + KEY, keep="first")
    assert len(development) == 8430 and not development.spearman.isna().any()
    means = development.groupby(KEY, as_index=False).agg(
        mean_spearman=("spearman", "mean"), seeds=("seed", "nunique"),
        mean_mae=("mae", "mean"), mean_top10_recall=("top10_recall", "mean"),
        mean_best10_regret=("best10_regret", "mean"))
    assert len(means) == 281 and (means.seeds == 30).all()
    means = means.sort_values(["mean_spearman"] + KEY,
                              ascending=[False, True, True, True, True])
    means.to_csv(OUT / "development_281_recipes.csv", index=False)
    return {"development": means, "development_rows": len(development)}


def confirmation_report() -> dict:
    confirm = audited("refresh20261021_confirmation")
    motif = audited("refresh20261021_motif")
    assert len(confirm) == 400 and len(motif) == 120
    frozen = json.loads((EVIDENCE / "reports/frozen_recipes.json").read_text(encoding="utf-8"))
    assert len(frozen["recipes"]) == 4 and frozen["development_rows"] == 8430
    baseline = confirm.query("model == 'RF' and features == 'P' and selector == 'all' and target == 'raw'").set_index("seed").spearman
    xgb = confirm.query("model == 'XGB' and features == 'P' and selector == 'all' and target == 'raw'").set_index("seed").spearman
    assert len(baseline) == len(xgb) == 100
    table = []
    for key, group in confirm.groupby(KEY):
        scores = group.set_index("seed").spearman.sort_index()
        delta = scores - baseline
        assert len(scores) == 100 and delta.notna().all()
        table.append({"recipe": recipe_label(key), "mean_spearman": float(scores.mean()),
                      "mean_ci95": ci(scores.to_numpy()), "paired_delta_vs_RF_P": float(delta.mean()),
                      "delta_ci95": ci(delta.to_numpy()), "wins": int((delta > 1e-12).sum()),
                      "ties": int((delta.abs() <= 1e-12).sum()), "losses": int((delta < -1e-12).sum()),
                      "mean_mae": float(group.mae.mean()),
                      "mean_top10_recall": float(group.top10_recall.mean()),
                      "mean_best10_regret": float(group.best10_regret.mean())})
    motif_table = []
    for key, group in motif.groupby(KEY):
        motif_table.append({"recipe": recipe_label(key),
                            "mean_spearman": float(group.spearman.mean()),
                            "mean_ci95": ci(group.spearman.to_numpy()),
                            "mean_top10_recall": float(group.top10_recall.mean()),
                            "mean_best10_regret": float(group.best10_regret.mean())})
    fused = []
    pred_dir = EVIDENCE / "runs/refresh20261021_confirmation/checkpoints/cells"
    for seed in sorted(confirm.seed.unique()):
        truth = indices = None
        ranks = []
        for recipe in frozen["recipes"][:3]:
            row = confirm[confirm.seed.eq(seed)]
            for field, value in recipe.items():
                row = row[row[field].eq(value)]
            assert len(row) == 1
            pred = pd.read_csv(pred_dir / row.iloc[0].prediction_file).sort_values("canonical_index")
            if truth is None:
                truth = pred.truth.to_numpy()
                indices = pred.canonical_index.to_numpy()
            else:
                assert np.array_equal(indices, pred.canonical_index.to_numpy())
            ranks.append(rankdata(pred.prediction.to_numpy()) / len(pred))
        score = float(np.corrcoef(rankdata(truth), rankdata(np.mean(ranks, axis=0)))[0, 1])
        fused.append({"seed": int(seed), "spearman": score})
    fused_df = pd.DataFrame(fused)
    fused_df.to_csv(OUT / "confirmation_frozen_top3_rank_fusion.csv", index=False)
    fusion_scores = fused_df.set_index("seed").spearman
    comparisons = {}
    for name, comparator in [("RF_P", baseline), ("XGB_P", xgb),
                              ("per_seed_best_single", confirm.groupby("seed").spearman.max())]:
        delta = fusion_scores - comparator
        comparisons[name] = {"mean_delta": float(delta.mean()), "ci95": ci(delta.to_numpy()),
                             "wins": int((delta > 1e-12).sum()),
                             "ties": int((delta.abs() <= 1e-12).sum()),
                             "losses": int((delta < -1e-12).sum())}
    fusion = {"mean_spearman": float(fusion_scores.mean()),
              "mean_ci95": ci(fusion_scores.to_numpy()), "paired": comparisons}
    result = {"frozen_recipes": frozen["recipes"], "confirmation": table,
              "motif": motif_table, "rank_fusion_top3": fusion}
    (OUT / "main_confirmation_and_motif.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def draw(development: pd.DataFrame, main: dict) -> None:
    plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    top = development.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([recipe_label(tuple(row[k] for k in KEY)) for _, row in top.iterrows()],
            top.mean_spearman, color="#276F98")
    ax.set_xlabel("30种子平均Spearman（横轴从0.46起）")
    ax.set_title("开发阶段：281个唯一配方中的前12名")
    ax.set_xlim(.46, .50)
    fig.tight_layout()
    fig.savefig(OUT / "figure_1_development_top12.png", dpi=180)
    plt.close(fig)

    rows = main["confirmation"]
    labels = [r["recipe"] for r in rows] + ["冻结前三等权秩融合"]
    deltas = [r["paired_delta_vs_RF_P"] for r in rows] + [main["rank_fusion_top3"]["paired"]["RF_P"]["mean_delta"]]
    bounds = [r["delta_ci95"] for r in rows] + [main["rank_fusion_top3"]["paired"]["RF_P"]["ci95"]]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.errorbar(deltas, y, xerr=[[d - lo for d, (lo, hi) in zip(deltas, bounds)],
                               [hi - d for d, (lo, hi) in zip(deltas, bounds)]],
                fmt="o", color="#276F98", capsize=4)
    ax.axvline(0, color="#555", linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("相对RF/P的100种子配对Spearman差及bootstrap 95%区间")
    ax.set_title("冻结确认：配对增益")
    fig.tight_layout()
    fig.savefig(OUT / "figure_2_confirmation_paired.png", dpi=180)
    plt.close(fig)

    ref = json.loads((AUDITS / "reference_confirmation_paired_20261022.json").read_text(encoding="utf-8"))
    records = ref["paired_comparisons"]
    y = np.arange(len(records))
    delta = [r["mean_delta"] for r in records]
    bounds = [r["bootstrap_95ci"] for r in records]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.errorbar(delta, y, xerr=[[d - lo for d, (lo, hi) in zip(delta, bounds)],
                                [hi - d for d, (lo, hi) in zip(delta, bounds)]],
                fmt="o", color="#2C8A75", capsize=4)
    ax.axvline(0, color="#555", linewidth=1)
    ax.set_yticks(y, [r["recipe"] for r in records])
    ax.set_xlabel("相对ET+PKWE的100种子配对Spearman差")
    ax.set_title("参考序列补充特征：确认结果")
    fig.tight_layout()
    fig.savefig(OUT / "figure_3_reference_confirmation.png", dpi=180)
    plt.close(fig)

    random_means = {r["recipe"]: r["mean_spearman"] for r in main["confirmation"]}
    motif_rows = main["motif"]
    labels = [r["recipe"] for r in motif_rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.0))
    ax.bar(x - .18, [random_means[s] for s in labels], width=.36, label="随机划分100种子", color="#276F98")
    ax.bar(x + .18, [r["mean_spearman"] for r in motif_rows], width=.36,
           label="115–119片段分组30种子", color="#D39447")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, .55)
    ax.set_ylabel("平均Spearman")
    ax.set_title("片段分组外推压力测试")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figure_4_motif_extrapolation.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    development = fit_report()
    main_results = confirmation_report()
    draw(development["development"], main_results)
    print(json.dumps({"development_rows": development["development_rows"],
                      "unique_development_recipes": len(development["development"]),
                      "rank_fusion": main_results["rank_fusion_top3"],
                      "figures": 4}, ensure_ascii=False))


if __name__ == "__main__":
    main()
