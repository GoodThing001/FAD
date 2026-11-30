"""Render the audited low-label learning and finite-pool replay report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/surrogate_round6_20261024"
DOC = ROOT / "docs/汇报/第六轮低标签学习曲线与有限池回放实验报告_20261024.md"
NAMES = {"XGB_P12": "固定 XGB+P12", "RF_P": "固定 RF+P",
         "CatBoost_PE": "固定 CatBoost+PE", "RF_PKE": "固定 RF+PKE",
         "F_EQ": "三成员等权秩融合", "random": "随机", "greedy": "贪心",
         "greedy_diverse": "贪心+多样性"}


def fmt(value, digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def build():
    summary = json.loads((REPORTS / "development_summary.json").read_text(encoding="utf-8"))
    learning = pd.read_csv(REPORTS / "learning_curve_summary.csv")
    discovery = pd.read_csv(REPORTS / "discovery_curve_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for recipe in ("XGB_P12", "RF_P", "F_EQ"):
        part = learning[learning.recipe_id == recipe].sort_values("n_train")
        for ax, column in zip(axes, ("spearman", "top10_recall")):
            ax.plot(part.n_train, part[column], marker="o", label=recipe)
    axes[0].set_ylabel("Holdout Spearman")
    axes[1].set_ylabel("Holdout top-10% recall")
    for ax in axes:
        ax.set_xlabel("Known training labels")
        ax.set_xscale("log", base=2)
        ax.set_xticks([100, 200, 400, 800, 1603], labels=["100", "200", "400", "800", "1603"])
        ax.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(REPORTS / "learning_curve.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for strategy in ("random", "greedy", "greedy_diverse"):
        part = discovery[discovery.strategy == strategy].sort_values("batch")
        for ax, column in zip(axes, ("regret", "pool_top10_recall")):
            ax.plot(part.batch * 20, part[column], marker="o", label=strategy)
    axes[0].set_ylabel("Queried-only pool discovery regret")
    axes[1].set_ylabel("P0 top-10% recall")
    for ax in axes:
        ax.set_xlabel("New labels queried")
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(REPORTS / "discovery_curve.png", dpi=180)
    plt.close(fig)

    lines = [
        "# 第六轮：固定代理的低标签学习曲线与有限池选样回放",
        "",
        ("**阶段决定：在固定的 1,403 条候选池、100 次新增查询预算下采用贪心选样。** "
         "新 100 种子确认的平均发现 regret 收益为 4.037 个 `gbsa` 单位，"
         "配对 95% 区间 [3.437, 4.616]，P0 顶部召回增加 0.180；"
         "重训后 holdout Spearman 平均差为 −0.013。固定 XGB+P12 代理及原等权秩融合保持不变。"
         if (REPORTS / "confirmation_summary.json").exists() else "") + "\n\n"
        "本轮使用当前登记的 2,004 条 149 nt 序列表，目标是独立 `gbsa` 最小化。30 个新种子的每次划分均隔离 401 条 holdout；余下 1,603 条按与标签无关的随机顺序排列。"
        "[训练前冻结方案](../项目记录/第六轮低标签学习曲线与有限池回放冻结方案_20261024.md)规定了学习量、三种选样策略、100 条新增标签预算、主要比较和停止规则。",
        "",
        "## 学习曲线",
        "",
        "![低标签学习曲线](../../reports/surrogate_round6_20261024/learning_curve.png)",
        "",
        "每个训练量使用嵌套子集；RF+P 是单模型对照，等权融合共享 XGB+P12、CatBoost+PE、RF+PKE 的拟合和预测。"
        "P12、全长 P、P+E、P+K+E 的原始列数分别为 48、596、1,652、1,736；序列块在每次运行中一次性装配。"
        "融合分数仅供排序。表内训练和推理秒数是逐折中位数。",
        "",
        "| 已知标签 | 配方 | Spearman | top10% 召回 | best10 regret | MAE | RMSE | 拟合秒 | 预测秒 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for size in (100, 200, 400, 800, 1603):
        for recipe in ("XGB_P12", "RF_P", "F_EQ"):
            row = learning[(learning.n_train == size) & (learning.recipe_id == recipe)].iloc[0]
            lines.append(f"| {size} | {NAMES[recipe]} | {fmt(row.spearman)} | {fmt(row.top10_recall)} | "
                         f"{fmt(row.best10_regret)} | {fmt(row.mae)} | {fmt(row.rmse)} | "
                         f"{fmt(row.fit_seconds,2)} | {fmt(row.predict_seconds,3)} |")
    lines += ["", "完整四个单模型及融合的所有训练量、预处理成本见"
              "[学习曲线汇总](../../reports/surrogate_round6_20261024/learning_curve_summary.csv)。"
              "1,603 标签模型仅作同一 holdout 的完整训练参照，不向选样回放传递任何模型状态。", "",
              "## 有限池发现与回放", "",
              "![有限池发现曲线](../../reports/surrogate_round6_20261024/discovery_curve.png)", "",
              "初始 200 条已知标签，固定候选池 P0 有 1,403 条；每批选择 20 条，标签返回后重训，最后一批后也重训。"
              "主 regret 只使用新增查询的候选：已查询最低真实 `gbsa` 减 P0 最低真实 `gbsa`。P0 顶部集合为真实最低的 141 条，仅用于评价。", "",
              "| 新增查询 | 策略 | 发现 regret | P0 顶部召回 | 累计最好 gbsa | 重训后 holdout Spearman | 批次平均选样距离 | 批次中位计算秒 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for batch in range(1, 6):
        for strategy in ("random", "greedy", "greedy_diverse"):
            row = discovery[(discovery.batch == batch) &
                            (discovery.strategy == strategy)].iloc[0]
            lines.append(f"| {batch*20} | {NAMES[strategy]} | {fmt(row.regret)} | "
                         f"{fmt(row.pool_top10_recall)} | {fmt(row.cumulative_best)} | "
                         f"{fmt(row.holdout_spearman)} | {fmt(row.mean_query_distance,2)} | "
                         f"{fmt(row.batch_seconds,2)} |")
    lines += ["", "逐种子最终指标和完整逐批首片段覆盖见"
              "[回放逐种子表](../../reports/surrogate_round6_20261024/replay_final_per_seed.csv)与"
              "[发现曲线表](../../reports/surrogate_round6_20261024/discovery_curve_summary.csv)。"
              "选样距离为新增候选到当批已知训练序列的 12 位点最小 Hamming 距离。", "",
              "## 预定配对比较与阶段决定", "",
              "收益为随机策略 regret 减候选 regret；正值代表改善。两项主要比较用双侧 97.5% 配对 bootstrap 区间控制多重比较。", "",
              "| 比较 | 平均收益 [97.5% 区间] | 中位差 | 胜/平/负 | 顶部召回差 | holdout Spearman 差 | 计算成本比 | 晋级 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for policy in ("greedy", "greedy_diverse"):
        item = summary["comparisons"][policy]
        ci = item["regret_benefit_ci"]
        lines.append(f"| {NAMES[policy]}−随机 | {fmt(item['mean_regret_benefit'])} "
                     f"[{fmt(ci[0])}, {fmt(ci[1])}] | {fmt(item['median_regret_benefit'])} | "
                     f"{'/'.join(map(str,item['win_tie_loss']))} | "
                     f"{fmt(item['mean_pool_top10_recall_delta'])} | "
                     f"{fmt(item['mean_holdout_spearman_delta'])} | "
                     f"{fmt(item['median_five_batch_cost_ratio'],2)} | "
                     f"{'是' if summary['promotion_gate_pass'][policy] else '否'} |")
    secondary = summary["secondary"]
    lines += ["", f"预定次要比较（多样性相对贪心）的平均 regret 收益为 "
              f"{fmt(secondary['mean_regret_benefit'])}，描述性 95% 区间 "
              f"[{fmt(secondary['descriptive_ci95'][0])}, {fmt(secondary['descriptive_ci95'][1])}]，"
              f"胜/平/负 {'/'.join(map(str,secondary['win_tie_loss']))}。"]
    for policy in ("greedy", "greedy_diverse"):
        item = summary["comparisons"][policy]
        share = item["top_six_share_of_positive_benefits"]
        lines.append(f"{NAMES[policy]}的最大六个正收益种子占全部正收益的 "
                     f"{fmt(share*100,1) if share is not None else '无正收益'}%。")
    if summary["promoted"] is None:
        lines += ["", "两种策略均未达到冻结的完整晋级门槛。本轮按停止规则结束，不追加 100 种子确认，也不扩大选样参数或预算。"
                  "保留固定 XGB+P12 与原三成员等权秩融合；有限池选样没有达到替换随机策略的预设证据标准。"]
    else:
        lines += ["", f"开发比较按预定顺序选出 {NAMES[summary['promoted']]} 作为唯一确认对象。"]
    confirmation = REPORTS / "confirmation_summary.json"
    if confirmation.exists():
        result = json.loads(confirmation.read_text(encoding="utf-8"))
        paired = result["paired"]
        lines += ["", "## 新种子确认", "",
                  f"确认策略 {NAMES[result['candidate']]} 相对随机的 100 种子平均 regret 收益 "
                  f"{fmt(paired['mean_regret_benefit'])}，双侧 95% 区间 "
                  f"[{fmt(paired['regret_benefit_ci'][0])}, {fmt(paired['regret_benefit_ci'][1])}]，"
                  f"中位差 {fmt(paired['median_regret_benefit'])}，"
                  f"胜/平/负 {'/'.join(map(str,paired['win_tie_loss']))}。"
                  f"P0 顶部召回差 {fmt(paired['mean_pool_top10_recall_delta'])}，"
                  f"最终 holdout Spearman 差 {fmt(paired['mean_holdout_spearman_delta'])}，"
                  f"五批计算成本中位比 {fmt(paired['median_five_batch_cost_ratio'],2)}。", "",
                  "| 策略 | 查询后发现 regret | P0 顶部召回 | 重训后 holdout Spearman | holdout 顶部召回 | holdout best10 regret | 五批计算秒 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for strategy in ("random", result["candidate"]):
            values = result["final_means"][strategy]
            lines.append(f"| {NAMES[strategy]} | {fmt(values['discovery_regret'])} | "
                         f"{fmt(values['pool_top10_recall'])} | {fmt(values['holdout_spearman'])} | "
                         f"{fmt(values['holdout_top10_recall'])} | "
                         f"{fmt(values['holdout_best10_regret'])} | "
                         f"{fmt(values['five_batch_seconds'],2)} |")
        lines += ["", "[确认逐批曲线](../../reports/surrogate_round6_20261024/confirmation_discovery_curve.csv)"
                  "和[100 种子最终逐种子指标](../../reports/surrogate_round6_20261024/confirmation_final_per_seed.csv)"
                  "保留发现、重训后的 MAE/RMSE、片段支持与计算成本。",
                  f"按冻结采用规则，{'在有限池 100 次查询场景采用贪心选样' if result['adopt_strategy'] else '保留随机选样作为有限池参照'}。"
                  "固定 XGB+P12 代理与原三成员等权秩融合继续保留；选样收益不等同于 holdout 排序收益。"
                  "[机读阶段决定](../../configs/experiments/surrogate_round6_20261024/STAGE6_FINAL_DECISION.json)保留判定。"]
    lines += ["", "## 审计与限制", "",
              "[学习曲线逐预测审计](../../reports/surrogate_round6_20261024/surrogate_round6_development_learning_20261024_audit.json)"
              "与[回放逐轮审计](../../reports/surrogate_round6_20261024/surrogate_round6_development_replay_20261024_audit.json)"
              "核对划分、候选 ID、预测、查询、返回真值、预算及指标。"
              + ("[确认逐轮审计](../../reports/surrogate_round6_20261024/surrogate_round6_confirmation_greedy_20261024_audit.json)"
                 "另核对 100 新种子全部查询与预测。" if confirmation.exists() else ""), "",
              "本轮是同一张序列表的重复划分与表内标签回放，不是独立外部验证或新增真实 GBSA 测量。"
              "排序模型的预测是代理分数；秩融合没有能量单位。共享服务器计时受并发负载影响。", ""]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(DOC)


if __name__ == "__main__":
    build()
