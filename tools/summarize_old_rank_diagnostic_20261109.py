"""Summarize training support and export examples from saved OLD diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/spearman_gain_20261109_r1/old_rank_error_diagnostic"


def main():
    target = OUT / "supplementary_readout.json"
    if target.exists():
        raise FileExistsError(target)
    queries = pd.read_csv(OUT / "query_diagnostics.csv")
    with np.load(OUT / "pair_counts.npz", allow_pickle=False) as z:
        counts = {k: z[k].astype(np.int64) for k in z.files}
    identity = pd.read_csv(ROOT / "configs/experiments/spearman_gain_20261109_r1/row_identity.csv")
    identity = identity[identity.source.isin(["D0", "N"])].copy()
    identity["A"] = identity.Sequence.str.slice(114, 119)
    identity["B"] = identity.Sequence.str.slice(132, 139)
    truth = queries.drop_duplicates("index").set_index("index").truth
    gap = np.abs(truth.reindex(counts["index_i"]).to_numpy() -
                 truth.reindex(counts["index_j"]).to_numpy())
    n = counts["n"]
    supplement = {
        "fragment_inventory": {source: {"A_distinct": int(f.A.nunique()), "B_distinct": int(f.B.nunique())}
                               for source, f in identity.groupby("source")},
        "fragment_overlap": {key: len(set(identity.loc[identity.source.eq("D0"), key]) &
                                     set(identity.loc[identity.source.eq("N"), key])) for key in ("A", "B")},
        "distance_means": queries[["d_old", "d_N", "d_augmented"]].mean().to_dict(),
        "conditional_support_persistence": [],
        "stable_switches": [],
    }
    for minimum in (5, 8):
        support = counts["both_near3_AB"]
        eligible = support >= minimum
        bad = eligible & (counts["wrong_p_near3_AB"] >= .8 * support)
        supplement["conditional_support_persistence"].append({
            "minimum_supported_cotests": minimum, "eligible": int(eligible.sum()),
            "persistent": int(bad.sum()), "rate": float(bad.sum() / eligible.sum()),
        })
        for field in ("corrected_b", "broken_b", "corrected_p", "broken_p"):
            mask = (n >= minimum) & (counts[field] >= .8 * n)
            supplement["stable_switches"].append({
                "minimum_cotests": minimum, "type": field, "pairs": int(mask.sum()),
                "gap_gt6_pairs": int((mask & (gap > 6)).sum()),
            })
    # High-recurrence cases illustrate both changes and residual errors.
    cases = [
        ("N重复纠正", 268, 1716),
        ("N重复引入错序", 356, 970),
        ("P重复引入错序", 642, 1170),
        ("两位差异的局部对比", 1201, 1204),
        ("片段分别覆盖仍错", 727, 1098),
    ]
    case_rows, case_details = [], []
    for label, i, j in cases:
        q0 = queries[queries["index"].eq(i)].set_index("seed")
        q1 = queries[queries["index"].eq(j)].set_index("seed")
        common = q0.index.intersection(q1.index)
        r0, r1 = q0.loc[common], q1.loc[common]
        yi, yj = float(truth.loc[i]), float(truth.loc[j])
        truth_sign = np.sign(yi - yj)
        record = {"case": label, "candidate_i": identity.iloc[i].candidate_id,
                  "candidate_j": identity.iloc[j].candidate_id, "cotests": len(common),
                  "truth_i": yi, "truth_j": yj, "gap": abs(yi-yj)}
        for arm in ("T_OLD", "T_B", "P_B"):
            record["wrong_" + arm] = int((np.sign(r0["prediction_" + arm] - r1["prediction_" + arm]) == -truth_sign).sum())
        case_rows.append(record)
        for seed in common:
            row = {**record, "seed": int(seed)}
            for endpoint, frame in (("i", r0), ("j", r1)):
                for column in ("prediction_T_OLD", "prediction_T_B", "prediction_P_B",
                               "d_old", "d_augmented", "coverage_old", "coverage_augmented"):
                    row[column + "_" + endpoint] = frame.loc[seed, column]
            case_details.append(row)
    pd.DataFrame(case_rows).to_csv(OUT / "selected_cases.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(case_details).to_csv(OUT / "selected_case_predictions.csv", index=False, encoding="utf-8-sig")
    target.write_text(json.dumps(supplement, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(case_rows).to_string(index=False))


if __name__ == "__main__":
    main()
