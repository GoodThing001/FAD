"""Summarize recurring saved errors and prepare figures for the ranking report."""
from pathlib import Path
import json
import os
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/ksite_saved_rank_diagnostic_20261110"


def main():
    started, cpu = time.perf_counter(), time.process_time()
    target = OUT / "support_extension.json"
    if target.exists():
        raise FileExistsError(target)
    queries = pd.read_csv(OUT / "query_rank_records.csv.gz")
    q = queries[queries.task.eq("OLD")]
    pair = pd.read_csv(OUT / "repeated_pairs_OLD.csv.gz")
    identities = pd.read_csv(ROOT / "data/latest_20261021/dataset.csv", usecols=["candidate_id", "Sequence"])
    by_id = {value: i for i, value in enumerate(identities.candidate_id)}
    n = len(identities)
    counts = {key: np.zeros(n * n, dtype=np.uint8) for key in
              ("exact_AB_near2", "both_B_unseen", "both_near2", "d1_test_pair")}
    close_pairs = []
    sites = np.array([115,116,117,118,119,133,134,135,136,137,138,139]) - 1
    codes = np.array([list(s) for s in identities.Sequence])[:, sites]
    for seed, group in q.groupby("seed"):
        ix = group["index"].to_numpy()
        i, j = np.triu_indices(len(group), 1)
        left, right = np.minimum(ix[i], ix[j]), np.maximum(ix[i], ix[j])
        keys = left * n + right
        d, ac, bc = (group[k].to_numpy() for k in ("d_train", "A_count", "B_count"))
        near = (d[i] <= 2) & (d[j] <= 2)
        complete = near & (ac[i] > 0) & (ac[j] > 0) & (bc[i] > 0) & (bc[j] > 0)
        local = (codes[ix[i]] != codes[ix[j]]).sum(axis=1) == 1
        for key, mask in dict(exact_AB_near2=complete, both_B_unseen=(bc[i] == 0) & (bc[j] == 0),
                              both_near2=near, d1_test_pair=local).items():
            counts[key][keys] += mask.astype(np.uint8)
        for x, y, index in zip(i[local], j[local], keys[local]):
            rowx, rowy = group.iloc[x], group.iloc[y]
            sign = np.sign(rowx.truth - rowy.truth)
            close_pairs.append(dict(seed=int(seed), key=int(index), id_left=identities.candidate_id.iloc[index // n],
                id_right=identities.candidate_id.iloc[index % n],
                P_wrong=float((1-sign*np.sign(rowx.prediction_P_B-rowy.prediction_P_B))/2),
                K_wrong=float((1-sign*np.sign(rowx.prediction_K_SITE-rowy.prediction_K_SITE))/2)))
    indices = np.array([min(by_id[x],by_id[y])*n+max(by_id[x],by_id[y]) for x,y in
                        zip(pair.id_left, pair.id_right)])
    for key, values in counts.items():
        pair[key] = values[indices]
        pair[key + "_rate"] = values[indices] / pair.n
    pair.to_csv(OUT / "OLD_repeated_pairs_support.csv.gz", index=False, compression="gzip")
    hard = pair.n.ge(5) & pair.both_wrong_rate.ge(.8) & pair.truth_gap.ge(3)
    strict = hard & pair.exact_AB_near2_rate.ge(.8)
    pair[strict].sort_values("truth_gap", ascending=False).to_csv(OUT / "OLD_supported_persistent_errors.csv", index=False)
    local = pd.DataFrame(close_pairs)
    local.to_csv(OUT / "OLD_single_mutant_test_pairs.csv", index=False)
    local_unique = local.groupby(["key", "id_left", "id_right"], as_index=False).agg(
        occurrences=("seed", "size"), P_error=("P_wrong", "mean"), K_error=("K_wrong", "mean"))
    local_unique["gain"] = local_unique.P_error-local_unique.K_error
    local_unique.to_csv(OUT / "OLD_single_mutant_test_pairs_unique.csv", index=False)
    q_totals = q.groupby("candidate_id").agg(appearances=("seed", "size"), loss=("loss_P_B", "sum"))
    families = []
    rng = np.random.default_rng(2026111002)
    for a, group in q.groupby("A"):
        c = group.groupby("candidate_id").gain_K.sum().to_numpy()
        sampled = rng.integers(0,len(c),size=(2000,len(c)))
        ci = np.quantile(c[sampled].sum(axis=1)/30,[.025,.975])
        families.append(dict(A=a, contribution=c.sum()/30, low=ci[0], high=ci[1],
                             unique_sequences=len(c), appearances=len(group)))
    pd.DataFrame(families).to_csv(OUT / "OLD_A_family_descriptive_intervals.csv", index=False)
    summary = dict(
        old_pairs_n5_common_wrong80_gap3=int(hard.sum()),
        with_both_near2_at_least80pct=int((hard & pair.both_near2_rate.ge(.8)).sum()),
        with_both_exact_AB_near2_at_least80pct=int(strict.sum()),
        with_both_B_unseen_at_least80pct=int((hard & pair.both_B_unseen_rate.ge(.8)).sum()),
        strict_support_definition="both query endpoints d_train<=2 and exact A and B each present in training; >=80% of appearances",
        single_mutant_test_pair_appearances=len(local), single_mutant_unique_pairs=len(local_unique),
        single_mutant_unique_mean_P_error=float(local_unique.P_error.mean()),
        single_mutant_unique_mean_K_error=float(local_unique.K_error.mean()),
        single_mutant_unique_gain_wins=int(local_unique.gain.gt(0).sum()),
        single_mutant_unique_gain_losses=int(local_unique.gain.lt(0).sum()),
        single_mutant_unique_gain_ties=int(local_unique.gain.eq(0).sum()),
        largest10pct_sequences_fraction_P_rank_loss=float(q_totals.loss.nlargest(int(np.ceil(len(q_totals)*.1))).sum()/q_totals.loss.sum()),
        post_hoc=True, new_fit=0, new_predict=0, new_measurement=0)
    s = pd.read_csv(OUT / "strata_summary.csv")
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False, "font.size":11})
    fig, axes = plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
    distance = s[s.task.eq("OLD") & s.field.eq("distance")].copy()
    x = np.arange(len(distance))
    axes[0].bar(x-.17,distance.within_sp_P_B,.34,label="P_B",color="#35669a")
    axes[0].bar(x+.17,distance.within_sp_K_SITE,.34,label="K_SITE",color="#c47936")
    axes[0].set_xticks(x,[f"距离 {row.level}\n{row.appearance_fraction:.1%} 测试出现" for row in distance.itertuples()])
    axes[0].set_ylim(0,.65)
    axes[0].set_ylabel("层内平均 Spearman")
    axes[0].set_title("OLD 每个距离层均未超过 P_B")
    axes[0].legend(frameon=False)
    cross = s[s.task.eq("OLD") & s.field.eq("distance_coverage")].copy()
    labels = [v.replace("|A_only"," / 仅A已见").replace("|A+B"," / A、B均已见") for v in cross.level]
    y = np.arange(len(cross))
    axes[1].barh(y,cross.contribution_K,color=np.where(cross.contribution_K>0,"#3c8463","#c47936"))
    axes[1].errorbar(cross.contribution_K,y,xerr=np.array([cross.contribution_K-cross.contribution_cluster_low,
        cross.contribution_cluster_high-cross.contribution_K]),fmt="none",ecolor="#384046",capsize=3)
    axes[1].set_yticks(y,labels)
    axes[1].invert_yaxis()
    axes[1].axvline(0,color="#555555",lw=.8)
    axes[1].set_xlabel("对总体 ΔSp 的贡献（各层可相加）")
    axes[1].set_title("K_SITE − P_B；线段为描述性聚类区间")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT / "OLD_distance_coverage.png",dpi=160)
    fig.savefig(OUT / "OLD_distance_coverage.svg")
    plt.close(fig)
    summary["wall_seconds"] = time.perf_counter()-started
    summary["cpu_seconds"] = time.process_time()-cpu
    target.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    main()
