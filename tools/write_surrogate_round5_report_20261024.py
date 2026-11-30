"""Write the fifth-round Chinese report from audited machine-readable outcomes."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/surrogate_round5_20261024"
DOC = ROOT / "docs/汇报/第五轮固定P12损失与顶部发现实验报告_20261024.md"


def num(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def signed(value, digits=4):
    return "—" if value is None else f"{value:+.{digits}f}"


def ci(row):
    return f"{signed(row['mean_benefit'])} [{signed(row['ci'][0])},{signed(row['ci'][1])}]"


def main() -> None:
    summary = json.loads((OUT / "development_summary.json").read_text(encoding="utf-8"))
    random, motif = summary["random"], summary["motif"]
    audits = {phase: json.loads((OUT / f"{summary[phase]['run_id']}_audit.json").read_text(encoding="utf-8"))
              for phase in ("random", "motif")}
    assert all(value["status"] == "PASS" for value in audits.values())
    chosen = summary["chosen_candidate"]
    conf = None
    if chosen:
        conf = json.loads((OUT / "confirmation_summary.json").read_text(encoding="utf-8"))
        assert conf["candidate"] == chosen
        conf_audit = json.loads((OUT / "surrogate_round5_confirmation_random_20261024_audit.json").read_text(encoding="utf-8"))
        assert conf_audit["status"] == "PASS" and conf_audit["prediction_files"] == 600
    names = {"B01": "RF+P", "B": "固定 XGB+P12", "B03": "CatBoost+PE",
             "B04": "RF+PKE", "L1": "XGB+P12 / Pseudo-Huber",
             "L2": "XGB+P12 / 加权平方误差", "F_EQ": "固定三成员等权秩融合"}
    lines = [
        "# 第五轮：固定 P12 与 XGB 参数的损失函数及顶部发现比较",
        "",
        "本轮以当前登记的 2,004 条 149 nt 序列表的独立 `gbsa` 为目标，固定 P12 表示与 XGB 参数，只比较 Pseudo-Huber（L1）和顶部加权平方误差（L2）相对原平方误差（B）的顶部发现收益。"
        + ("**最终决定：采用 " + names[chosen] + "。**" if conf and conf["adopt"] else "**最终决定：保留固定 XGB+P12 平方误差。**"),
        "",
        "## 冻结方案与执行",
        "",
        "[训练前冻结方案](../项目记录/第五轮固定P12损失与顶部发现冻结方案_20261024.md)和[机读规则](../../configs/experiments/surrogate_round5_20261024/frozen_plan.json)预先限定两个新候选、随机与第一片段分组各 30 个新种子、两个主要比较及 Bonferroni 校正。L1 的残差 `r=预测−真实`，损失 `δ²(√(1+(r/δ)²)−1)`，其中 `δ` 为当前训练集 `gbsa` 总体标准差；L2 将当前训练集标签低于或等于 20% 分位数的样本权重设为 2，其余为 1，再归一至均值 1。所有阈值与尺度只由训练部分计算。当前 5090 环境 XGBoost 3.2.0 已通过[自定义目标和样本权重接口检查](../../reports/surrogate_round5_20261024/api_probe.json)。",
        "",
        "外层划分使用随机 61001–61030 和按 115–119 位第一片段分组的 63001–63030，各配方共用划分。保留 RF+P、CatBoost+PE、RF+PKE 和原三成员等权秩融合。顶部指标按分数保留 12 位小数后、再按候选原表索引打破并列；Spearman 使用未舍入分数。融合分数无能量单位，因此不计算能量 MAE/RMSE。所有运行经 `scripts/run_experiment.py`，以 nohup、6 个训练 worker 和逐单元检查点执行。",
        "",
        "## 排序、顶部发现与能量误差",
        "",
        "表中为外层测试的 30 种子均值，best-10 regret、MAE 和 RMSE 越低越好。",
        "",
        "| 配方 | 随机 Spearman | 随机 top10% 召回 | 随机 regret | 随机 MAE | 随机 RMSE | 分组 Spearman | 分组 top10% 召回 | 分组 regret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for recipe in ("B01", "B", "B03", "B04", "L1", "L2", "F_EQ"):
        a, b = random["means"][recipe], motif["means"][recipe]
        lines.append(f"| {names[recipe]} | {num(a['spearman'])} | {num(a['top10_recall'])} | {num(a['best10_regret'])} | {num(a['mae'])} | {num(a['rmse'])} | {num(b['spearman'])} | {num(b['top10_recall'])} | {num(b['best10_regret'])} |")
    lines += ["", "两个主要比较中，regret 收益为 B 减候选；排序与召回收益为候选减 B。校正后的双侧 97.5% 区间以种子为重采样单位。regret 胜/平/负按绝对差 `1e-12` 划分，平局保留，不套用排序任务的胜率门槛。", "",
              "| 比较 | 随机 regret 收益 [97.5% 区间] | regret 胜/平/负 | 随机 ΔSpearman | 随机 Δ召回 | 分组 regret 收益 | 分组 ΔSpearman | 分组 Δ召回 | 晋级 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|" ]
    for recipe in ("L1", "L2"):
        a, b = random["comparisons"][recipe], motif["comparisons"][recipe]
        r = a["best10_regret"]
        lines.append(f"| {recipe}−B | {ci(r)} | {r['wins']}/{r['ties']}/{r['losses']} | {signed(a['spearman']['mean_benefit'])} | {signed(a['top10_recall']['mean_benefit'])} | {signed(b['best10_regret']['mean_benefit'])} | {signed(b['spearman']['mean_benefit'])} | {signed(b['top10_recall']['mean_benefit'])} | {'是' if summary['promotion'][recipe]['pass'] else '否'} |")
    lines += ["", "[逐种子配对与拟合成本](../../reports/surrogate_round5_20261024/paired_per_seed.csv)保留全部 60 个外层划分上两个候选的差值。L1 的随机 Spearman 增加约 0.006，但在 best-10 regret 上为 0 胜、23 平、7 负；L2 为 2 胜、24 平、4 负。排序均值的变化没有转化为本轮主终点的收益。", ""]
    lines += ["", "## 计算成本与距离分层", "",
              "下表为随机开发单外层折计时中位数，单位秒；拟合和推理是同一共享服务器上的相对比较。P12 为 48 列；融合共享其三个成员训练。原始序列块在每个运行中一次性装配，其公共耗时未分摊到各配方。", "",
              "| 配方 | 输入列 | 训练部分预处理 | 拟合或成员拟合 | 测试预测（融合含成员预处理） | L/B 拟合比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for recipe in ("B01", "B", "B03", "B04", "L1", "L2", "F_EQ"):
        cost = random["costs"][recipe]
        ratio = summary["promotion"].get(recipe, {}).get("candidate_fit_ratio")
        lines.append(f"| {names[recipe]} | {cost.get('feature_columns', '成员共享')} | {num(cost.get('preprocess_seconds'), 3)} | {num(cost.get('fit_seconds', cost.get('member_fit_seconds')), 3)} | {num(cost.get('predict_seconds', cost.get('member_preprocess_predict_seconds')), 3)} | {num(ratio, 2)} |")
    lines += ["", "最近训练集 12 位点 Hamming 距离按 1、2、≥3 分层。每折不足 20 条的层记为缺失，不填零。片段分组中的距离 1 层每折平均约 6 条，因此均不可评价。下表为可评价的分组外推层均值；完整[逐种子分层](../../reports/surrogate_round5_20261024/distance_per_seed.csv)和[分层汇总](../../reports/surrogate_round5_20261024/distance_summary.csv)还列出随机分层、顶部召回及能量误差。", "",
              "| 配方 | 距离 2 Spearman | 距离 2 regret | 距离 ≥3 Spearman | 距离 ≥3 regret |",
              "|---|---:|---:|---:|---:|"]
    distance = __import__("pandas").read_csv(OUT / "distance_summary.csv")
    for recipe in ("B", "L1", "L2"):
        rows = distance.loc[distance.phase.eq("motif") & distance.recipe_id.eq(recipe)].set_index("distance_band")
        near, far = rows.loc["2"], rows.loc["3plus"]
        lines.append(f"| {names[recipe]} | {num(near.mean_spearman)} | {num(near.mean_best10_regret)} | {num(far.mean_spearman)} | {num(far.mean_best10_regret)} |")
    lines.append("")
    if conf:
        c = conf["comparison"]
        r = c["best10_regret"]
        lines += ["## 条件 100 种子确认", "",
                  f"仅 {names[chosen]} 达到冻结开发门槛，因此在新随机种子 62001–62100 上重复固定配方和匹配对照，没有追加参数搜索。确认 regret 收益 {ci(r)}（双侧配对 95% 区间），胜/平/负 {r['wins']}/{r['ties']}/{r['losses']}；ΔSpearman {signed(c['spearman']['mean_benefit'])}，Δtop10% 召回 {signed(c['top10_recall']['mean_benefit'])}，拟合时间比 {num(conf['median_fit_ratio'],2)}。按[冻结确认规则](../../configs/experiments/surrogate_round5_20261024/frozen_plan.json)，决定为**{'采用新损失' if conf['adopt'] else '保留固定平方误差'}**。完整[确认汇总](../../reports/surrogate_round5_20261024/confirmation_summary.json)和[逐预测审计](../../reports/surrogate_round5_20261024/surrogate_round5_confirmation_random_20261024_audit.json)可复核。", ""]
    else:
        lines += ["## 冻结决定", "", "L1 和 L2 均未达到事先冻结的完整晋级门槛，因此结束本轮，保留固定 XGB+P12 平方误差及原等权秩融合；没有启动条件 100 种子确认，也没有扩大损失、阈值或权重范围。完整[开发汇总](../../reports/surrogate_round5_20261024/development_summary.json)和[机读决定](../../configs/experiments/surrogate_round5_20261024/STAGE5_DECISION.json)记录各项门槛结果。", ""]
    lines += ["## 审计与已知限制", "",
              f"[随机审计](../../reports/surrogate_round5_20261024/{random['run_id']}_audit.json)与[分组审计](../../reports/surrogate_round5_20261024/{motif['run_id']}_audit.json)均为 PASS：各核对 30 个精确划分、210 份逐候选预测、真值、最近训练集距离、训练内损失参数、全部指标与固定融合重建。完整运行包保存在[evidence/surrogate_round5_20261024/runs](../../evidence/surrogate_round5_20261024/runs)。",
              "", "**已知限制。** 随机和片段分组均为同一张序列表的重复划分，不是独立外部验证。共享服务器计时会受并发负载影响。既有 NUPACK 特征仍按暂定 30℃ 条件解释；本轮未引入结构新特征。表中 `gbsa` 是现有计算评分，模型预测并非新增 MMGBSA 计算。", ""]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(DOC)


if __name__ == "__main__":
    main()
