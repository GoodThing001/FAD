"""Decision metrics for the frozen round-one rank fusion, using audited predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "evidence/refresh_20261021/runs"
AUDITS = ROOT / "reports/dataset_refresh_20261021"
OUT = ROOT / "reports/feature_round2_20261024"
FROZEN = ROOT / "evidence/refresh_20261021/reports/frozen_recipes.json"
KEY = ("model", "features", "selector", "target")


def ci(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(31024)
    means = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def rank_metrics(truth: np.ndarray, score: np.ndarray) -> dict[str, float]:
    n_top = max(1, int(np.ceil(len(truth) * .1)))
    order_truth = np.argsort(truth)
    order_score = np.argsort(score)
    return {
        "spearman": float(np.corrcoef(rankdata(truth), rankdata(score))[0, 1]),
        "top10_recall": float(len(set(order_truth[:n_top]) & set(order_score[:n_top])) / n_top),
        "best10_regret": float(np.min(truth[order_score[:10]]) - np.min(truth)),
    }


def phase(run_id: str, expected: int, old_fusion: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    audit = json.loads((AUDITS / f"{run_id}_prediction_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["prediction_files"] == expected * 4
    run = RUNS / run_id
    assert (run / "DONE").is_file()
    metrics = pd.read_csv(run / "metrics.csv")
    assert len(metrics) == expected * 4
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["recipes"]
    assert len(frozen) == 4
    rows = []
    for seed, group in metrics.groupby("seed", sort=True):
        assert len(group) == 4
        aligned = []
        for recipe in frozen[:3]:
            cell = group
            for field in KEY:
                cell = cell[cell[field].eq(recipe[field])]
            assert len(cell) == 1
            pred = pd.read_csv(run / "checkpoints/cells" / cell.iloc[0].prediction_file)
            pred = pred.sort_values("candidate_id").reset_index(drop=True)
            assert len(pred) == int(cell.iloc[0].n_test)
            aligned.append(pred)
        first = aligned[0]
        for pred in aligned[1:]:
            assert first.candidate_id.equals(pred.candidate_id)
            assert first.canonical_index.equals(pred.canonical_index)
            assert np.array_equal(first.truth.to_numpy(), pred.truth.to_numpy())
        score = np.mean([rankdata(pred.prediction.to_numpy()) / len(pred) for pred in aligned], axis=0)
        result = rank_metrics(first.truth.to_numpy(), score)
        if old_fusion is not None:
            old = old_fusion.loc[old_fusion.seed.eq(seed), "spearman"]
            assert len(old) == 1 and abs(result["spearman"] - float(old.iloc[0])) < 1e-12
        rows.append({"seed": int(seed), "n_test": len(first), **result})
    out = pd.DataFrame(rows)
    assert len(out) == expected
    label = "confirmation" if expected == 100 else "motif"
    out.to_csv(OUT / f"{label}_fusion_per_seed.csv", index=False)
    summary: dict = {"run_id": run_id, "audit_status": audit["status"], "seeds": expected,
                     "fusion": {m: {"mean": float(out[m].mean()), "ci95": ci(out[m].to_numpy())}
                                for m in ("spearman", "top10_recall", "best10_regret")},
                     "paired": []}
    for recipe in frozen:
        baseline = group = metrics
        for field in KEY:
            baseline = baseline[baseline[field].eq(recipe[field])]
        assert len(baseline) == expected
        baseline = baseline.set_index("seed").loc[out.seed]
        record = {"baseline": "/".join(recipe[k] for k in KEY)}
        for name in ("spearman", "top10_recall", "best10_regret"):
            # Positive is better for every reported paired effect.
            diff = (baseline[name].to_numpy() - out[name].to_numpy()
                    if name == "best10_regret" else out[name].to_numpy() - baseline[name].to_numpy())
            record[name] = {"mean_benefit": float(diff.mean()), "ci95": ci(diff),
                            "wins": int(np.sum(diff > 1e-12)),
                            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                            "losses": int(np.sum(diff < -1e-12))}
        summary["paired"].append(record)
    return out, summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(AUDITS / "final_20261024/confirmation_frozen_top3_rank_fusion.csv")
    _, confirmation = phase("refresh20261021_confirmation", 100, previous)
    _, motif = phase("refresh20261021_motif", 30, None)
    report = {"interpretation": "Equal-weight rank fusion is a ranking score, without GBSA units; no energy MAE/RMSE.",
              "confirmation": confirmation, "motif": motif}
    (OUT / "existing_fusion_decision_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v["fusion"] for k, v in report.items() if k in ("confirmation", "motif")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
