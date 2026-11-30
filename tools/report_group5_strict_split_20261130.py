"""Audit the saved strict split predictions and publish paired results."""
from collections import Counter
import json
import tarfile

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata
from sklearn.model_selection import train_test_split

from run_group5_final_20261129 import ROOT, bootstrap, metrics, write
from run_group5_strict_split_20261130 import BASE, OUT, TAG


VARIANTS = {
    "fixed_85": "固定 TabPFN，4882 条训练",
    "fixed_70": "固定 TabPFN，4020 条训练",
    "tuned_70": "验证集选参，4020 条训练",
    "native_median_70": "固定 TabPFN 中位数，4020 条训练",
}
PREDICTIONS = {
    "fixed_85": "test_previous_mean",
    "fixed_70": "test_mean",
    "tuned_70": "test_tuned",
    "native_median_70": "test_median",
}


def audit(table, splits):
    previous = {s["seed"]: s for s in json.loads((BASE / "shared_splits.json").read_text())
                if s["task"] == "all_sources"}
    truth, ids, sources = table.gbsa.to_numpy(), table.candidate_id.to_numpy(str), table.source.to_numpy(str)
    saved_grid = pd.read_csv(OUT / "validation_grid.csv")
    grid = json.loads((OUT / "grid.json").read_text())
    assert len(grid) == 69 and len(saved_grid) == len(splits) * len(grid)
    with tarfile.open(ROOT / "evidence" / TAG / "delivery.tar.gz") as archive:
        original_timestamps = {member.name: member.mtime for member in archive if member.isfile()}
    recomputed, validation, counts = [], [], Counter()
    score_error = 0.
    assert [s["seed"] for s in splits] == list(range(112901001, 112901101))
    for split in splits:
        seed = split["seed"]
        prior = previous[seed]
        train, valid, test = (np.array(split[key]) for key in ("train", "validation", "test"))
        assert (len(train), len(valid), len(test)) == (4020, 862, 862)
        assert np.array_equal(np.sort(np.r_[train, valid, test]), np.arange(len(table)))
        assert np.array_equal(test, prior["test"])
        replay_train, replay_valid = train_test_split(prior["train"], test_size=862,
            random_state=seed + 106001, stratify=sources[prior["train"]])
        assert np.array_equal(train, np.sort(replay_train)) and np.array_equal(valid, replay_valid)
        cell = OUT / "cells" / f"{seed}.npz"
        selection_file = OUT / "cells" / f"{seed}_selection.json"
        selected = json.loads(selection_file.read_text())
        assert original_timestamps[cell.relative_to(ROOT).as_posix()] >= original_timestamps[
            selection_file.relative_to(ROOT).as_posix()]
        with np.load(cell, allow_pickle=False) as saved:
            for key in ("train", "validation", "test"):
                assert np.array_equal(saved[key], split[key])
            assert np.allclose(saved["validation_truth"], truth[valid], rtol=0, atol=1e-11)
            assert np.allclose(saved["test_truth"], truth[test], rtol=0, atol=1e-11)
            assert np.array_equal(saved["test_ids"], ids[test])
            assert np.isfinite(saved["validation_candidates"]).all()
            values = np.array([pearsonr(rankdata(truth[valid]), rankdata(p)).statistic
                               for p in saved["validation_candidates"]])
            local = saved_grid[saved_grid.seed == seed].sort_values("candidate")
            assert local.candidate.tolist() == list(range(len(grid))) and sum(local.selected) == 1
            score_error = max(score_error, float(np.max(np.abs(values - local.validation_spearman.to_numpy()))))
            chosen = selected["candidate"]
            assert chosen == int(np.argmax(local.validation_spearman.to_numpy()))
            assert local.iloc[chosen].selected and abs(values[chosen] - values.max()) < 1e-12
            assert all(selected[key] == value for key, value in grid[chosen].items())
            assert abs(values[chosen] - selected["validation_spearman"]) < 1e-12
            with np.load(BASE / "cells" / f"all_sources_{seed}_full_train.npz", allow_pickle=False) as old:
                assert np.array_equal(old["mean"], saved["test_previous_mean"])
            for variant, field in PREDICTIONS.items():
                pred = saved[field]
                assert pred.shape == (len(test),) and np.isfinite(pred).all()
                for scope in ["all", *sorted(set(sources))]:
                    keep = np.ones(len(test), dtype=bool) if scope == "all" else sources[test] == scope
                    recomputed.append(dict(seed=seed, variant=variant, source=scope, test_rows=int(keep.sum()),
                        **metrics(truth[test][keep], pred[keep], ids[test][keep])))
            validation.append(dict(seed=seed, fixed=float(values[0]), tuned=float(values[chosen])))
            counts[chosen] += 1
    assert score_error < 1e-12
    frame = pd.DataFrame(recomputed)
    reference = pd.read_csv(OUT / "test_metrics.csv")
    keys = ["seed", "variant", "source"]
    observed = frame.set_index(keys).sort_index()
    expected = reference.set_index(keys).sort_index()
    assert observed.index.equals(expected.index) and observed.index.is_unique
    delta = float(np.max(np.abs(observed.to_numpy() - expected[observed.columns].to_numpy())))
    assert delta < 1e-10
    write(OUT / "independent_audit.json", dict(status="PASS", splits=len(splits), grid_size=len(grid),
        validation_scores_checked=len(saved_grid), test_metric_rows=len(frame),
        maximum_validation_difference=score_error, maximum_test_metric_difference=delta,
        all_partitions_disjoint=True, test_indices_reused=True, selected_by_validation_only=True,
        model_calls_added=0))
    return frame, pd.DataFrame(validation), counts, grid


def summarise(frame):
    keys = [c for c in frame if c not in ("seed", "variant", "source", "test_rows")]
    rng = np.random.default_rng(20261130)
    summary, contrasts = [], []
    for (variant, source), part in frame.groupby(["variant", "source"]):
        for key in keys:
            summary.append(dict(variant=variant, source=source, metric=key, **bootstrap(part[key], rng)))
    overall = frame[frame.source == "all"]
    for method, baseline in [("tuned_70", "fixed_70"), ("fixed_70", "fixed_85"), ("tuned_70", "fixed_85")]:
        a = overall[overall.variant == method].set_index("seed")
        b = overall[overall.variant == baseline].set_index("seed")
        assert a.index.equals(b.index)
        for key in keys:
            diff = a[key].to_numpy() - b[key].to_numpy()
            favourable = -diff if key in ["MAE", "RMSE", "best10_regret", "top20_true_gbsa_mean"] else diff
            contrasts.append(dict(method=method, baseline=baseline, metric=key, **bootstrap(diff, rng),
                wins=int((favourable > 1e-12).sum()), ties=int((abs(favourable) <= 1e-12).sum()),
                losses=int((favourable < -1e-12).sum())))
    pd.DataFrame(summary).to_csv(OUT / "metric_summary.csv", index=False)
    paired = pd.DataFrame(contrasts)
    paired.to_csv(OUT / "paired_comparisons.csv", index=False)
    return overall.groupby("variant").mean(numeric_only=True), paired


def main():
    assert (ROOT / "runs" / TAG / "DONE").is_file()
    completion = json.loads((OUT / "execution_complete.json").read_text())
    assert completion["splits"] == 100
    table = pd.read_csv(ROOT / "data/prepared/fad_5744_group5_20261129/dataset.csv")
    splits = json.loads((OUT / "splits.json").read_text())
    frame, validation, counts, grid = audit(table, splits)
    overall, paired = summarise(frame)
    winning = [dict(candidate=candidate, count=n, **grid[candidate]) for candidate, n in counts.most_common()]
    pd.DataFrame(winning).to_csv(OUT / "selected_configurations.csv", index=False)
    chosen_pfn_only = sum(row["count"] for row in winning if row["ridge_weight"] == 0)
    target = paired[(paired.method == "tuned_70") & (paired.baseline == "fixed_70")
                    & (paired.metric == "spearman")].iloc[0]
    previous = paired[(paired.method == "tuned_70") & (paired.baseline == "fixed_85")
                      & (paired.metric == "spearman")].iloc[0]
    headline = pd.read_csv(OUT / "metric_summary.csv")
    sp = headline[(headline.variant == "tuned_70") & (headline.source == "all") & (headline.metric == "spearman")].iloc[0]
    rows = []
    for label, name in VARIANTS.items():
        row = overall.loc[label]
        rows.append(f"| {name} | {row.spearman:.5f} | {row.pearson:.5f} | {row.MAE:.5f} | "
                    f"{row.RMSE:.5f} | {row.R2:.5f} | {row.top10_recall:.2%} | {row.precision20:.2%} |")
    source_rows = []
    for name, group in frame[(frame.variant == "tuned_70") & (frame.source != "all")].groupby("source"):
        source_rows.append(f"| {name} | {group.test_rows.mean():.1f} | {group.spearman.mean():.5f} | "
                           f"{group.MAE.mean():.5f} | {group.RMSE.mean():.5f} |")
    report = f"""# 5744 条数据的严格三分调参结果

每折使用 4020 条训练、862 条验证、862 条测试。共 100 个来源分层划分，测试索引沿用上一轮 85%／15% 留出，便于逐折同题比较。每折先按验证 Spearman 从 69 个预定组合中选参，再计算测试成绩。所有模型拟合及 M/J 标准化限于当折训练数据。

| 配方 | Spearman | Pearson | MAE | RMSE | R² | Top 10% 召回 | Precision@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

**调参后测试 Spearman 为 {sp['mean']:.5f}**，95% 划分区间 [{sp.low:.5f}, {sp.high:.5f}]。相对同为 4020 条训练的固定均值基线，配对差为 **{target['mean']:+.5f}**，95% 划分区间 [{target.low:+.5f}, {target.high:+.5f}]，胜／平／负为 {int(target.wins)}／{int(target.ties)}／{int(target.losses)}。相对上一轮固定 4882 条训练，配对差为 {previous['mean']:+.5f}，95% 区间 [{previous.low:+.5f}, {previous.high:+.5f}]。

固定配方验证 Spearman 平均为 {validation.fixed.mean():.5f}，所选配置的验证均值为 {validation.tuned.mean():.5f}。100 折中有 {chosen_pfn_only} 折选择仅使用 TabPFN 输出，{100-chosen_pfn_only} 折选择引入岭回归，其中 {sum(row['count'] for row in winning if row['ridge_weight']==1)} 折选择纯岭回归。最终测试值对应在真实使用流程中先验证再选参的策略。各折的配置可查 `selected_configurations.csv`。

| 调参后测试来源 | 每折测试数 | Spearman | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(source_rows)}

前 20 条命中定义为进入当折测试池的真实前 10%。此前发布的固定 85% 训练中位数选样值为 63.10%，表中 85% 行使用均值排序。配对区间由固定数据上的 100 次划分重采样得到。此前各来源的测试序列及其汇总成绩已经做过历史评估，本次复用索引用于同题比较。一次新序列盲测需要另外封存数据。

运行共完成 {completion['tabpfn_fits']} 次 TabPFN 上下文拟合、{completion['tabpfn_predictions']} 次 TabPFN 预测、{completion['ridge_fits']} 次岭回归拟合。复核读取全部 100 份逐折预测、6900 项验证分数和 2400 行测试指标。复核新增模型调用为 0。
"""
    (OUT / "结果报告.md").write_text(report, encoding="utf-8")
    write(OUT / "final_summary.json", dict(status="COMPLETE_AUDITED", splits=100,
        metrics=overall.drop(columns="seed").to_dict(orient="index"),
        primary_paired_spearman=target.to_dict(), previous_paired_spearman=previous.to_dict(),
        selected_pfn_only=chosen_pfn_only))
    print(report)


if __name__ == "__main__":
    main()
