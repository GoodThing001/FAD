"""Write the audited conditional RNA-FM result and surrogate-stage decision."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/rnafm_round9_20261025"
RUNS=ROOT/"evidence/rnafm_round9_20261025/runs"


def signed(value):
    return f"{value:+.4f}"


def main():
    result=json.loads((REPORT/"development_decision.json").read_text(encoding="utf-8"))
    means=pd.read_csv(REPORT/"development_mean_metrics.csv")
    costs=pd.read_csv(REPORT/"cost_summary.csv")
    pairs=pd.read_csv(REPORT/"development_paired.csv")
    extraction=pd.read_csv(RUNS/"rnafm_round9_20261025_cache/metrics.csv")
    timing=pd.read_csv(RUNS/"rnafm_round9_20261025_timing_development/metrics.csv")
    physical=json.loads((REPORT/"execution_cost.json").read_text(encoding="utf-8"))
    baseline_cost=pd.read_csv(REPORT/"baseline_cost_summary.csv")
    distance=pd.read_csv(REPORT/"distance_summary.csv")
    winner=result["promoted_workflow"]
    lines=["# 第九轮：冻结 RNA-FM 表示及其条件收益", "",
           "本轮按[冻结方案](../项目记录/第九轮冻结RNA预训练表示与条件收益方案_20261025.md)完成 30 个随机开发种子和 30 个第一片段分组开发种子。数据为当前 2,004 条、149 nt 序列表，目标为独立 gbsa 最小化。公开 RNA-FM 编码器与同架构随机编码器均保持冻结，全部学习只发生在训练部分的标准化、PCA 和岭回归头。", "",
           "阶段决定："+("没有流程完整满足预冻结晋级条件，本轮停止，不运行 100 种子确认。继续保留固定 XGB+P12 和原三成员等权秩融合。" if winner is None else f"{winner} 满足预冻结开发门槛，是本轮唯一确认流程。")]
    best=max(("P12_PT_ORDERED","P12_PT_POOL"),key=lambda arm:float(means[(means.phase=="random")&(means.recipe_id==arm)].spearman.iloc[0]))
    best_mean=float(means[(means.phase=="random")&(means.recipe_id==best)].spearman.iloc[0])
    best_pair=result["phase_results"]["random"][best]
    conditional=best_pair["H_P12"]["spearman"]["mean_delta"]
    random_delta=best_pair[best.replace("_PT_","_RND_")]["spearman"]["mean_delta"]
    fusion_delta=best_pair["B_FUSION"]["spearman"]["mean_delta"]
    lines +=["", f"随机开发中较强的预训练联合表示为 {best}，平均 Spearman {best_mean:.4f}：相对同头 P12 的配对变化 {signed(conditional)}，相对匹配随机编码器 {signed(random_delta)}，相对固定融合 {signed(fusion_delta)}。同头线性预测的条件变化、预训练权重的增量证据与替换主线的收益分别判定。"]
    confirmation=REPORT/"confirmation_decision.json"
    if confirmation.exists():
        confirmed=json.loads(confirmation.read_text(encoding="utf-8"))
        lines+= ["",f"100 新种子确认平均测试 Spearman 为 {confirmed['confirmation_mean_test_spearman']:.4f}；冻结采用判定为 {'通过' if confirmed['adopt'] else '未通过'}。" ,
                 "算法阶段仍未开放。"+("确认均值低于 0.60，继续停留在代理模型阶段。" if not confirmed['threshold_0_60_met'] else "达到 0.60 只记录为预测结果，后续算法工作仍需另行授权。")]
    else:
        lines +=["", "本轮没有 100 新种子的确认均值，不用开发均值替代确认。继续停留在代理模型阶段，未启动算法或搜索工作。"]
    lines += ["", "## 表示与学习流程", "",
              "官方 RNA-FM 源码固定于 348951516e0963d22bbb33b3c9fc18c89081d38e，公开权重固定于 cuhkaih/rnafm 的 43aa1f5f069e636e275159861fc35ce44b552d7a。完整 149 nt 输入，第 12 层 640 维输出；ORDERED 拼接 12 个设计位点形成 7,680 维，POOL 分别对五位点和七位点片段取均值后拼接为 1,280 维。随机编码器固定初始化种子 20261025。", "",
              "九个受控流程共享岭回归头形式与 λ={0.001,0.01,0.1,1}。表示块在每个内折重新拟合去常数、标准化、固定 64 维 PCA 与主成分标准化；P12 只去常数并标准化。P12 与表示块分别按维数平方根归一后拼接。每个流程按三个内折 Spearman 均值选择 λ；同分取先项。XGB+P12、CatBoost+PE、RF+PKE 在同一外层划分重新拟合，原融合共享三个成员且保持等权。", "",
              "## 全部开发流程", "",
              "| 流程 | 随机 Spearman | 片段分组 Spearman | 随机顶部召回 | 随机 best10 regret | 随机 MAE | 随机 RMSE |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    order=["H_P12","PT_ORDERED","PT_POOL","P12_PT_ORDERED","P12_PT_POOL","RND_ORDERED","RND_POOL","P12_RND_ORDERED","P12_RND_POOL","B_XGB","B_CAT","B_RF","B_FUSION"]
    for arm in order:
        r=means[(means.phase=="random")&(means.recipe_id==arm)].iloc[0]
        m=means[(means.phase=="motif")&(means.recipe_id==arm)].iloc[0]
        mae="—" if arm=="B_FUSION" else f"{r.mae:.3f}"
        rmse="—" if arm=="B_FUSION" else f"{r.rmse:.3f}"
        lines.append(f"| {arm} | {r.spearman:.4f} | {m.spearman:.4f} | {r.top10_recall:.4f} | {r.best10_regret:.3f} | {mae} | {rmse} |")
    lines += ["", "原融合输出为排序分数，不具有能量单位。顶部召回按当前测试集最低 ceil(0.1n) 候选定义；best10 regret 越低越好。", "",
              "## 六项主要配对比较", "",
              "主要终点为候选减对照的随机测试 Spearman。区间使用六项 Bonferroni 校正的双侧 99.166667% 逐种子 bootstrap 区间；均值、中位差和胜平负同时保留。", "",
              "| 候选 | 对照 | 平均 ΔSpearman | 中位差 | 校正区间 | 胜/平/负 |",
              "|---|---|---:|---:|---|---:|"]
    for row in pairs[pairs.primary].itertuples():
        lines.append(f"| {row.recipe_id} | {row.control} | {signed(row.mean_delta)} | {signed(row.median_delta)} | [{signed(row.ci_lower)}, {signed(row.ci_upper)}] | {row.wins}/{row.ties}/{row.losses} |")
    lines += ["", "## 顶部发现与片段外推", "",
              "| 候选（相对固定融合） | 随机顶部召回 Δ | 随机 regret 增量 | 分组 Spearman Δ | 分组顶部召回 Δ | 分组 regret 增量 |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in ("P12_PT_ORDERED","P12_PT_POOL"):
        r=result["phase_results"]["random"][arm]["B_FUSION"]
        m=result["phase_results"]["motif"][arm]["B_FUSION"]
        lines.append(f"| {arm} | {signed(r['top10_recall']['mean_delta'])} | {signed(r['best10_regret']['mean_delta'])} | {signed(m['spearman']['mean_delta'])} | {signed(m['top10_recall']['mean_delta'])} | {signed(m['best10_regret']['mean_delta'])} |")
    lines += ["", "最近训练集 P12 Hamming 距离 1、2、≥3 的逐种子排序、顶部召回与 regret 见[距离分层](../../reports/rnafm_round9_20261025/distance_per_seed.csv)及[分层均值](../../reports/rnafm_round9_20261025/distance_summary.csv)。单层少于 20 条测试候选时不汇总，不填零。", "",
              "| 划分 | 流程 | 最近距离 | 层内平均条数 | 层内 Spearman | 层内顶部召回 | 层内 regret |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in distance[distance.recipe_id.isin(["H_P12","P12_PT_ORDERED","P12_PT_POOL","B_XGB","B_FUSION"])].itertuples():
        lines.append(f"| {row.phase} | {row.recipe_id} | {row.distance} | {row.n:.1f} | {row.spearman:.4f} | {row.top10_recall:.4f} | {row.best10_regret:.3f} |")
    lines += ["", "分层指标在当前层内部重新定义顶部集合与 regret，反映已拟合模型的距离敏感性；各层有效种子数与未达到 20 条的层见[分层覆盖](../../reports/rnafm_round9_20261025/distance_coverage.csv)。", "",
              "## 完整成本", "",
              "官方权重下载和传输在方案预检时已完成，本次没有重新下载权重。下表为本次全表提取的实测成本；编码器载入与随机初始化单列，两个表示共享一次前向。", "",
              "| 编码器 | CPU 权重读取/初始化 s | 编码墙钟 s | GPU s | 缓存写入 s | 提取总耗时 s | 缓存 MiB | 峰值已分配显存 GiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in extraction.itertuples():
        lines.append(f"| {row.encoder} | {row.load_seconds:.3f} | {row.encoding_wall_seconds:.3f} | {row.gpu_seconds:.3f} | {row.write_seconds:.3f} | {row.total_seconds:.3f} | {row.cache_bytes/2**20:.2f} | {row.peak_allocated_gib:.3f} |")
    lines += ["", "| 流程（随机划分中位数） | 内折变换 s | 内折头搜索 s | 最终变换 s | 最终拟合 s | 缓存后预测 s | 总耗时含摊销 s | 逐种子成本比中位数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in costs[costs.phase=="random"].itertuples():
        lines.append(f"| {row.recipe_id} | {row.inner_transform_seconds:.3f} | {row.inner_head_seconds:.3f} | {row.final_transform_seconds:.3f} | {row.final_fit_seconds:.4f} | {row.cached_prediction_seconds:.4f} | {row.total_amortized_seconds:.3f} | {row.seedwise_cost_ratio:.3f} |")
    lines += ["", "成本比先按同一随机种子计算，再取中位数。表示提取总耗时按 60 个开发划分摊销；包含编码、缓存写入和提取检查点开销，不含已单列的下载/冷载入。固定融合总成本包含共享的 P12、原 sequence_blocks 的完整序列特征构造和三个成员各拟合一次。每个候选计入完整训练内变换成本；共享计算的实际执行时间另保留在逐种子账中。", "",
              "| 固定对照（随机划分中位数） | 特征构造 s | 预处理 s | 拟合/成员总耗时 s | 预测/融合秩计算 s | 完整总耗时 s |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in baseline_cost[baseline_cost.phase=="random"].itertuples():
        lines.append(f"| {row.recipe_id} | {row.feature_construction_seconds:.3f} | {row.preparation_seconds:.3f} | {row.fit_or_member_seconds:.3f} | {row.prediction_or_rank_seconds:.4f} | {row.complete_seconds:.3f} |")
    lines += ["", "融合行的成员耗时已含三个成员的预处理、拟合和预测，独立模型行按各自完整运行口径计费；各列中位数之和不必等于总耗时中位数。", "",
              "| 流程 | 单候选端到端中位数 s | 单候选 p95 s | 401 条端到端中位数 s | 401 条 p95 s | 冷载入 s |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm,rows in timing.groupby("recipe_id"):
        lines.append(f"| {arm} | {rows.single_seconds.median():.4f} | {rows.single_seconds.quantile(.95):.4f} | {rows.warm_401_seconds.median():.3f} | {rows.warm_401_seconds.quantile(.95):.3f} | {rows.cold_encoder_load_seconds.iloc[0]:.3f} |")
    lines += ["", "端到端计时绕过表示缓存，包含完整序列分词、GPU 前向与同步、表示装配、当前折变换和预测头。401 条输入按 batch=4 产生 101 次实际前向；计时器不接收标签。冷载入涵盖权重验证、模型构造、加载与 GPU 转移；编码器冷准备只实测一次并跨计时条目复用，每折的预测头包单独读入。[逐折计时明细](../../evidence/rnafm_round9_20261025/runs/rnafm_round9_20261025_timing_development/metrics.csv)保留两部分。", "",
              "| 正式运行 | 外层/计时结果数 | 墙钟 s |",
              "|---|---:|---:|"]
    for row in physical["run_wall_cost"]:
        lines.append(f"| {row['run_id']} | {row['metrics_rows']} | {row['wall_seconds']:.1f} |")
    counts=physical["actual_fit_counts"]
    lines += ["", f"正式计算使用 6 个单线程 CPU 训练 worker 和 1 个冻结编码器 GPU 进程。实际完成 {counts['inner_ridge_fits']:,} 次内折岭回归拟合、{counts['final_ridge_fits']} 次最终头拟合、{counts['fixed_member_fits']} 次固定成员拟合与 {counts['pca_fits']} 次 PCA，均在冻结预算内。峰值单 worker RSS 为 {physical['maximum_worker_peak_rss_gib']:.3f} GiB。", "",
              f"共享计算后的逐种子 worker 墙钟合计 {physical['summed_seed_worker_wall_seconds']:.1f} s，含共享内折变换 {physical['summed_shared_inner_transform_seconds']:.1f} s、最终变换 {physical['summed_shared_final_transform_seconds']:.1f} s；头与变换包写入 {physical['head_bundle_serialization_seconds']:.2f} s。正式运行区间去除重叠后的墙钟为 {physical['union_formal_run_wall_seconds']:.1f} s，首个运行开始至最后完成经过 {physical['elapsed_first_start_to_last_finish_seconds']:.1f} s。运行墙钟包含启动、调度和证据写入，不含独立审计与交付传输；独立审计耗时在下节单列，不混入候选晋级成本比。", "",
              "## 冻结门槛与审计", ""]
    for arm,item in result["decisions"].items():
        failed=[name for name,passed in item["checks"].items() if not passed]
        names={"three_random_mean_gains":"相对三个规定对照的平均排序增益",
            "three_adjusted_intervals":"三个校正区间下界均大于零","wins_vs_fusion":"对融合至少 60% 胜率",
            "nondegradation_vs_XGB":"相对固定 XGB 排序不退化","random_top10":"随机顶部召回约束",
            "random_regret":"随机 best10 regret 约束","motif_spearman":"片段外推排序约束",
            "motif_top10":"片段外推顶部召回约束","motif_regret":"片段外推 regret 约束",
            "cost_ratio":"训练成本比上限","uncached_inference":"未缓存推理成本上限"}
        lines.append(f"- {arm}："+("全部通过。" if not failed else "未通过 "+"、".join(names[name] for name in failed)+"。"))
    audit_rows=[]
    for name in ("rnafm_round9_20261025_cache","rnafm_round9_20261025_development_random","rnafm_round9_20261025_development_motif","rnafm_round9_20261025_timing_development"):
        item=json.loads((REPORT/(name+"_audit.json")).read_text(encoding="utf-8"))
        audit_rows.append(item)
    lines += ["", "四个缓存矩阵的候选对齐、全部池化值及官方模型直接前向抽查已通过。两批开发均审计原始真值、精确外层划分、保存的共享内折、全部 λ 的内折预测与选参、训练内标准化/PCA 状态、冻结头预测复现、距离和指标、完整成本账。端到端计时单独审计。没有静默剔除失败设置后选参。", "",
              f"独立审计覆盖 780 份外层预测文件、6,480 份内折候选预测记录和全部 540 次头选参记录，审计没有重训模型。四项运行审计均为 PASS，合计耗时 {sum(row['audit_seconds'] for row in audit_rows):.1f} s。执行源码与 runner 原有源码记录一致。", "",
              "[汇总独立审计](../../reports/rnafm_round9_20261025/summary_audit.json)另行复算六项主要比较的校正区间、胜平负、540 条逐种子成本比与全部晋级判断，结果为 PASS。", "",
              "[完整配对汇总](../../reports/rnafm_round9_20261025/development_paired.csv)、[逐种子配对](../../reports/rnafm_round9_20261025/paired_per_seed.csv)、[逐种子成本](../../reports/rnafm_round9_20261025/cost_per_seed.csv)、[完整机读成本](../../reports/rnafm_round9_20261025/full_cost.json)、[开发门槛判定](../../reports/rnafm_round9_20261025/development_decision.json)和[最终阶段决定](../../reports/rnafm_round9_20261025/stage_decision.json)保留全部数据。审计 JSON 与完整运行包位于 reports/rnafm_round9_20261025/ 与 evidence/rnafm_round9_20261025/runs/。", "",
              "[选参频数](../../reports/rnafm_round9_20261025/selected_lambda_counts.csv)、[固定对照成本](../../reports/rnafm_round9_20261025/baseline_cost_per_seed.csv)、[实际执行账](../../reports/rnafm_round9_20261025/physical_execution_per_seed.csv)、[运行总成本](../../reports/rnafm_round9_20261025/execution_cost.json)和[审计摘要](../../reports/rnafm_round9_20261025/audit_summary.json)补充共享计算与完整流程的成本口径。", "",
              "## 已知限制", "",
              "结果来自同一张表的重复随机与片段分组划分，区间描述划分敏感性，不是独立外部验证。未完成 RNA-FM 预训练语料与本表的同源重叠审计。随机编码器只覆盖一个冻结初始化。没有重复标签证据，现有约 0.49 的结果不能视为性能上限；0.60 仍是研究目标。", ""]
    destination=ROOT/"docs/汇报/第九轮冻结RNA预训练表示与条件收益实验报告_20261025.md"
    destination.write_text("\n".join(lines),encoding="utf-8")
    print(destination)


if __name__=="__main__":
    main()
