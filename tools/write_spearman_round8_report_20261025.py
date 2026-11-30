"""Render the audited round-eight decision as a Chinese research report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/spearman_round8_20261024"
RUNS = ROOT / "evidence/spearman_round8_20261024/runs"
FAMILIES = ("G_GROUP", "K_FRAG", "F_LOW_RANK")
NAMES = {"B_XGB": "固定 XGB+P12", "B_CAT": "固定 CatBoost+PE",
         "B_RF": "固定 RF+PKE", "B_FUSION": "固定三成员等权秩融合",
         "G_GROUP": "分组正则化主效应+二阶互作", "K_FRAG": "双片段核回归",
         "F_LOW_RANK": "低秩二阶互作"}


def number(value: float) -> str:
    return f"{value:+.4f}"


def main() -> None:
    result = json.loads((REPORT / "development_analysis.json").read_text(encoding="utf-8"))
    random = pd.read_csv(RUNS / result["phases"]["random"]["run_id"] / "metrics.csv")
    motif = pd.read_csv(RUNS / result["phases"]["motif"]["run_id"] / "metrics.csv")
    lines = ["# 第八轮：特征互作与片段核代理开发结果", "",
             "本轮使用当前 2004 条、149 nt 序列表及独立 gbsa 最小化目标。按冻结方案比较三类新代理、固定 XGB+P12 与原三成员等权秩融合；30 个随机划分和 30 个 115–119 片段分组划分使用各自共享的外层测试集。所有候选设置只在外层训练集的三个内折上选择，外层测试标签仅用于评价。", "",
             "## 开发结果", "",
             "| 配方 | 随机 Spearman | 片段分组 Spearman | 随机顶部召回 | 随机 best10 regret |",
             "|---|---:|---:|---:|---:|"]
    for recipe in ("B_XGB", "B_CAT", "B_RF", "B_FUSION") + FAMILIES:
        r, m = random[random.recipe_id == recipe], motif[motif.recipe_id == recipe]
        lines.append(f"| {NAMES[recipe]} | {r.spearman.mean():.4f} | {m.spearman.mean():.4f} | {r.top10_recall.mean():.4f} | {r.best10_regret.mean():.3f} |")
    lines += ["", "随机划分的主要配对比较以固定融合为对照；区间为预冻结三项比较 Bonferroni 校正后的逐种子 bootstrap 98.333% 区间。正的 ΔSpearman 表示新方法更好。", "",
              "| 新方法 | ΔSpearman [校正区间] | 胜/平/负 | 顶部召回 Δ | regret 增量 | 片段分组 ΔSpearman | 成本比中位数 | 晋级 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for family in FAMILIES:
        r, m = result["phases"]["random"]["families"][family], result["phases"]["motif"]["families"][family]
        s = r["spearman_vs_fusion"]
        lines.append(f"| {NAMES[family]} | {number(s['mean'])} [{number(s['ci'][0])}, {number(s['ci'][1])}] | {s['wins']}/{s['ties']}/{s['losses']} | {number(r['top10_vs_fusion']['mean'])} | {number(r['regret_increase_vs_fusion']['mean'])} | {number(m['spearman_vs_fusion']['mean'])} | {r['median_seedwise_total_cost_ratio']:.2f} | {'是' if result['decisions'][family]['pass'] else '否'} |")
    lines += ["", "成本比先在每个随机种子计算候选总耗时/同划分固定融合总耗时，再取 30 个比值的中位数。候选总耗时包含特征构造、全部内折搜索、外层重训和预测；固定融合包含三个固定成员各拟合一次。", "",
              "| 新方法（随机划分） | 特征构造 s | 内折搜索 s | 外层重训与预测 s | 仅测试批预测 s | 候选总耗时 s | 融合总耗时 s |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for family in FAMILIES:
        item = result["phases"]["random"]["families"][family]
        lines.append(f"| {NAMES[family]} | {item['median_feature_seconds']:.3f} | {item['median_inner_search_seconds']:.3f} | {item['median_final_fit_predict_seconds']:.3f} | {item['median_batch_prediction_seconds']:.4f} | {item['median_candidate_total_seconds']:.3f} | {item['median_fusion_total_seconds']:.3f} |")
    strata = pd.read_csv(REPORT / "distance_strata.csv")
    lines += ["", "## 最近训练样本距离分层", "",
              "仅汇总单个种子中至少有 20 条测试候选的距离层。表内为各合格种子分层 Spearman 均值。", "",
              "| 划分 | 最近 12 位点 Hamming 距离 | 合格种子 | 固定融合 | 分组正则 | 片段核 | 低秩互作 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for phase in ("random", "motif"):
        for distance in ("1", "2", ">=3"):
            subset = strata[(strata.phase == phase) & (strata.distance.astype(str) == distance)]
            if subset.empty:
                continue
            grouped = subset.groupby("recipe_id").spearman.mean()
            lines.append(f"| {'随机' if phase == 'random' else '片段分组'} | {distance} | {subset.seed.nunique()} | {grouped['B_FUSION']:.3f} | {grouped['G_GROUP']:.3f} | {grouped['K_FRAG']:.3f} | {grouped['F_LOW_RANK']:.3f} |")
    lines += ["", "各距离层样本数与逐种子结果见 [distance_strata.csv](../../reports/spearman_round8_20261024/distance_strata.csv)。", "",
              "## 冻结门槛判定", ""]
    for family in FAMILIES:
        failed = [key for key, passed in result["decisions"][family]["checks"].items() if not passed]
        lines.append(f"- {NAMES[family]}：{'全部通过' if not failed else '未通过 ' + '、'.join(failed)}。")
    promoted = result["promoted_family"]
    lines += ["", "## 阶段决定", ""]
    if promoted is None:
        lines.append("三类新流程均未完整满足预冻结开发门槛。本轮停止，不扩大参数格，也不启动 100 种子确认；继续保留固定 XGB+P12 与原等权融合。")
        lines.append("分组正则化在片段分组上的配对 Spearman 为 +0.0159，但随机主终点为 -0.0136，不能据片段分组的探索性优势替代预冻结主终点。")
    else:
        lines.append(f"{NAMES[promoted]} 完整通过开发门槛，依冻结顺序作为唯一 100 种子确认候选。开发均值不作为最终采用结论。")
    confirmation = REPORT / "confirmation_analysis.json"
    if confirmation.exists():
        item = json.loads(confirmation.read_text(encoding="utf-8"))
        lines.append("\n确认判定：" + ("采用该流程。" if item["adopt"] else "未通过确认门槛，保留固定对照。"))
        lines.append(f"确认 ΔSpearman={number(item['spearman_vs_fusion']['mean'])}，95% 区间 [{number(item['spearman_vs_fusion']['ci'][0])}, {number(item['spearman_vs_fusion']['ci'][1])}]。")
    lines += ["", "## 审计", "",
              "每个测试候选到外层训练集的 12 位点最近 Hamming 距离保存在逐预测文件。随机和片段分组运行的逐预测、精确划分、内折预测及选参记录均已独立验收，结果见 [随机审计](../../reports/spearman_round8_20261024/spearman_round8_development_random_v2_20261025_audit.json)、[片段分组审计](../../reports/spearman_round8_20261024/spearman_round8_development_motif_v2_20261025_audit.json)。[配对全表](../../reports/spearman_round8_20261024/development_paired.csv)、[成本全表](../../reports/spearman_round8_20261024/development_cost.csv)与[机读判定](../../reports/spearman_round8_20261024/development_analysis.json)保留全部数值。", "",
              "## 已知限制", "",
              "这里的随机与片段分组测试都来自同一张序列表的重复划分，不是独立外部验证。没有重复标签测量，不能据此设定可达性能上限。秩融合输出仅为排序分数，不具有能量单位。", ""]
    destination = ROOT / "docs/汇报/第八轮交互模型与片段核代理实验报告_20261025.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
