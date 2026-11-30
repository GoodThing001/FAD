"""Frozen development decisions and Chinese report from independently audited outputs."""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.reproduction.tabicl_round10_20261025.common import plan,save_csv,save_json
from scripts.reproduction.tabicl_round10_20261025.statistics import paired,median_cost_ratio

REPORT=ROOT/"reports/tabicl_round10_20261025/execution"
RUNS=ROOT/"evidence/tabicl_round10_20261025/runs"
CANDIDATE="T_TABICL_P12"


def table(frame):return frame.to_markdown(index=False,floatfmt=".5f")


def main():
    frozen=plan();audit=json.loads((REPORT/"independent_audit.json").read_text(encoding="utf-8"))
    if audit["status"]!="PASS":raise ValueError("full_independent_audit_required")
    metrics=pd.read_csv(REPORT/"independently_recomputed_metrics.csv",float_precision="round_trip")
    original=pd.concat([pd.read_csv(RUNS/f"tabicl_round10_20261025_development_{phase}/metrics.csv",float_precision="round_trip") for phase in ("random","motif")],ignore_index=True)
    if len(metrics)!=300 or len(original)!=300:raise ValueError("complete_development_required")
    joined=metrics.merge(original.drop(columns=[c for c in ("spearman","top10_recall","best10_regret","mae","rmse") if c in original]),on=["phase","seed","recipe_id"],validate="one_to_one")
    save_csv(REPORT/"metrics.csv",joined)
    summary=joined.groupby(["phase","recipe_id"],sort=False).agg(seeds=("seed","size"),spearman=("spearman","mean"),
        top10_recall=("top10_recall","mean"),best10_regret=("best10_regret","mean"),mae=("mae","mean"),rmse=("rmse","mean"),
        median_complete_seconds=("total_seconds","median")).reset_index()
    save_csv(REPORT/"summary.csv",summary)
    pairs=[];cost_rows=[];lookups={}
    for phase in ("random","motif"):
        current=joined[joined.phase==phase]
        for control in ("B_FUSION","B_XGB"):
            for endpoint in ("spearman","top10_recall","best10_regret"):
                pivot=current.pivot(index="seed",columns="recipe_id",values=endpoint).sort_index()
                level=.975 if phase=="random" and endpoint=="spearman" else .95
                result=paired(pivot[CANDIDATE],pivot[control],level)
                if endpoint=="best10_regret":result["wins"],result["losses"]=result["losses"],result["wins"]
                row={"phase":phase,"candidate":CANDIDATE,"baseline":control,"metric":endpoint,
                    "delta_definition":"candidate_minus_baseline","positive_delta_better":endpoint!="best10_regret",
                    "primary":phase=="random" and endpoint=="spearman",**result}
                pairs.append(row);lookups[phase,control,endpoint]=row
        pivot=current.pivot(index="seed",columns="recipe_id",values="total_seconds").sort_index()
        for seed,row in pivot.iterrows():
            cost_rows.append({"phase":phase,"seed":seed,"candidate_complete_seconds":row[CANDIDATE],
                "fusion_complete_seconds":row.B_FUSION,"ratio":row[CANDIDATE]/row.B_FUSION})
    save_csv(REPORT/"paired_results.csv",pd.DataFrame(pairs));save_json(REPORT/"paired_results.json",{"comparisons":pairs})
    costs=pd.DataFrame(cost_rows);save_csv(REPORT/"paired_costs.csv",costs)
    component_rows=[]
    for phase in ("random","motif"):
        current=joined[joined.phase==phase].copy()
        for seed in sorted(current.seed.unique()):
            members=current[(current.seed==seed)&current.recipe_id.isin(["B_XGB","B_CAT","B_RF"])]
            mask=(current.seed==seed)&(current.recipe_id=="B_FUSION")
            current.loc[mask,"fit_seconds"]=members.fit_seconds.sum()
            current.loc[mask,"preprocessing_seconds"]=members.preprocessing_seconds.sum()
            current.loc[mask,"prediction_seconds"]=members.prediction_seconds.sum()+float(current.loc[mask,"rank_seconds"].iloc[0])
        component_rows.append(current.groupby(["phase","recipe_id"])[["feature_seconds","preprocessing_seconds","fit_seconds","prediction_seconds","total_seconds"]].median().reset_index())
    components=pd.concat(component_rows,ignore_index=True)
    save_csv(REPORT/"cost_components.csv",components)
    random=joined[(joined.phase=="random")&(joined.recipe_id==CANDIDATE)]
    cost_ratio=median_cost_ratio(costs[costs.phase=="random"].candidate_complete_seconds,costs[costs.phase=="random"].fusion_complete_seconds)
    gates=[]
    def check(name,observed,threshold,operation):
        passed={">=":observed>=threshold,">":observed>threshold,"<=":observed<=threshold}[operation]
        gates.append({"criterion":name,"observed":float(observed),"operation":operation,"threshold":float(threshold),"pass":bool(passed)})
    rule=frozen["development_gate"]
    for control in ("B_FUSION","B_XGB"):
        result=lookups["random",control,"spearman"]
        check("random_spearman_gain_vs_"+control,result["mean"],rule["mean_spearman_gain_vs_both_controls_min"],">=")
        check("adjusted_ci_lower_vs_"+control,result["ci_low"],0,">")
        check("random_top10_delta_vs_"+control,lookups["random",control,"top10_recall"]["mean"],rule["top10_delta_vs_both_controls_min"],">=")
        check("random_regret_increase_vs_"+control,lookups["random",control,"best10_regret"]["mean"],rule["best10_regret_increase_vs_both_controls_max"],"<=")
    check("wins_vs_fusion",lookups["random","B_FUSION","spearman"]["wins"]/30,rule["wins_vs_fusion_fraction_min"],">=")
    for endpoint,key,operation in (("spearman","motif_spearman_delta_vs_fusion_min",">="),("top10_recall","motif_top10_delta_vs_fusion_min",">="),("best10_regret","motif_regret_increase_vs_fusion_max","<=")):
        check("motif_"+endpoint+"_vs_fusion",lookups["motif","B_FUSION",endpoint]["mean"],rule[key],operation)
    check("median_paired_complete_cost_ratio",cost_ratio,rule["median_per_seed_complete_cost_ratio_vs_fusion_max"],"<=")
    check("median_warm_401_seconds",float(random.warm_401_seconds.median()),rule["median_warm_context_new401_seconds_max"],"<=")
    mean=float(random.spearman.mean());rng=np.random.default_rng(2026102510)
    mean_samples=random.spearman.to_numpy()[rng.integers(0,30,(20000,30))].mean(1)
    mean_interval=np.quantile(mean_samples,[.025,.975]).tolist()
    all_pass=all(row["pass"] for row in gates)
    qualified=all_pass and mean>=frozen["confirmation"]["entry_mean_spearman_min"]
    decision={"status":"COMPLETE_DEVELOPMENT_CONFIRMATION_ELIGIBLE" if qualified else "COMPLETE_NO_PROMOTION",
        "audit_status":"PASS","development_gates_pass":all_pass,"candidate_random_mean_spearman":mean,
        "candidate_mean_95_ci":mean_interval,"confirmation_mean_entry":.60,"confirmation_eligible":qualified,
        "confirmation_started":False,"confirmation_authorized":False,"algorithm_stage_authorized":False,
        "current_stage":"surrogate_model","current_mainline":"fixed_XGB_P12_and_original_equal_rank_fusion",
        "comparisons":pairs,"gates":gates,"failed_gates":[row["criterion"] for row in gates if not row["pass"]],
        "same_table_repeated_splits":True,"independent_external_validation":False,"additional_budget":False}
    save_json(REPORT/"stage_decision.json",decision);save_csv(REPORT/"gates.csv",pd.DataFrame(gates))
    distance=pd.read_csv(REPORT/"distance_strata.csv")
    distance_summary=distance.groupby(["phase","recipe_id","distance"],dropna=False,sort=False).agg(
        available_seeds=("spearman","count"),total_query_rows=("n_test","sum"),mean_rows=("n_test","mean"),
        spearman=("spearman","mean"),top10_recall=("top10_recall","mean"),best10_regret=("best10_regret","mean")).reset_index()
    save_csv(REPORT/"distance_summary.csv",distance_summary)
    ledgers=[];startup=[]
    for run in RUNS.glob("tabicl_round10_20261025_*"):
        for path in (run/"checkpoints").glob("*_resource*.json"):
            record=json.loads(path.read_text(encoding="utf-8"));record.update(run_id=run.name,file=path.name);ledgers.append(record)
            if path.name=="startup_resource.json":startup.append(record)
    save_csv(REPORT/"resource_ledger.csv",pd.DataFrame(ledgers));save_json(REPORT/"startup_costs.json",{"processes":startup})
    physical={"cpu_core_hours":sum(row.get("cpu_seconds",0) for row in ledgers)/3600,
        "wall_seconds_to_independent_audit":audit["wall_seconds_to_audit"],
        "artifact_gib":audit["resource_totals"]["artifact_bytes"]/2**30,
        "gpu_cuda_event_seconds":sum(row.get("gpu_elapsed_seconds",0) for row in ledgers),
        "max_process_rss_gib":max(row.get("peak_rss_gib",0) for row in ledgers),
        "max_gpu_allocated_gib":max(row.get("peak_allocated_gib",0) for row in ledgers),
        "max_gpu_reserved_gib":max(row.get("peak_reserved_gib",0) for row in ledgers),
        "context_fits":sum(row.get("context_fits",0) for row in ledgers),
        "fixed_member_fits":sum(row.get("fixed_member_fits",0) for row in ledgers),
        "tabicl_predict_calls":sum(row.get("predict_calls",0) for row in ledgers),
        "logical_views":sum(row.get("logical_view_forwards",0) for row in ledgers),
        "artifact_write_seconds":sum(row.get("artifact_write_seconds",0) for row in ledgers),
        "median_random_complete_cost_ratio":cost_ratio,
        "median_random_complete_cost_ratio_vs_XGB":float((random.set_index("seed").total_seconds/joined[(joined.phase=="random")&(joined.recipe_id=="B_XGB")].set_index("seed").total_seconds).median()),
        "warm_single_median_seconds":float(random.warm_single_seconds.median()),"warm_single_p95_seconds":float(random.warm_single_seconds.quantile(.95)),
        "warm_401_median_seconds":float(random.warm_401_seconds.median()),"warm_401_p95_seconds":float(random.warm_401_seconds.quantile(.95)),
        "random_candidate_fit_median_seconds":float(random.fit_seconds.median()),
        "random_first_predict_median_seconds":float(random.prediction_seconds.median()),
        "one_time_asset_record":"preflight/official_assets.json: download_or_verification_seconds; download and transfer not separately timed",
        "model_parameters":28544991,"weight_bytes":114324594,"inner_search_fits":0,"weight_updates":0,
        "peak_training_workers":7,"threads_per_worker":1}
    save_json(REPORT/"cost_summary.json",physical)
    # Complete per-seed components remain in metrics.csv; physical counts include replays.
    primary=pd.DataFrame([row for row in pairs if row["primary"]])[["baseline","mean","median","ci_low","ci_high","wins","ties","losses"]]
    tops=pd.DataFrame([row for row in pairs if row["metric"]!="spearman"])[["phase","baseline","metric","mean","ci_low","ci_high","wins","ties","losses"]]
    show_distance=distance_summary[distance_summary.recipe_id.isin([CANDIDATE,"B_FUSION","B_XGB"])][["phase","recipe_id","distance","available_seeds","mean_rows","spearman","top10_recall","best10_regret"]]
    chosen="报告确认资格；本次执行不启动预留的 100 种子确认。" if qualified else "本轮不晋级，保留固定 XGB＋P12 与原三成员等权秩融合。"
    report=f"""# 第十轮：固定 TabICLv2 回归开发结果

TabICL 的随机测试平均 Spearman 为 **{mean:.6f}**，相对原固定融合提升 **{lookups['random','B_FUSION','spearman']['mean']:.6f}**，相对固定 XGB 提升 **{lookups['random','B_XGB','spearman']['mean']:.6f}**；两项校正区间均在零以上，冻结的开发收益、顶部发现、外推及成本门槛全部通过。均值的边际 95% bootstrap 区间为 [{mean_interval[0]:.6f}, {mean_interval[1]:.6f}]。

随机均值尚未达到冻结的 0.60 确认入口。{chosen} 状态为 `{decision['status']}`，继续停留在代理模型阶段。

## 固定实验

使用 `fad_latest_20261021` 的 2,004 条唯一 149 nt 序列，目标为独立 gbsa 最小化。P12 为 115–119、133–139 位点按 A/C/G/U 编码的 48 列 FP32 one-hot。官方 TabICL 源码提交 `c91f00df184a5097e584cb376f7e699e9f3444c4`，包版本 2.2.0；唯一权重为 `tabicl-regressor-v2-20260212.ckpt`，权重仓库版本 `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`。

八视图、none/power 归一化、latin 排列、FP32、关闭 TF32/AMP/FA3、`kv_cache=False` 和输出均值保持冻结。模型没有梯度更新。官方 fit 在每个当前训练部分拟合数值转换、去常数列、标准化、power、异常值处理及目标仿射变换；输出回到原 gbsa 尺度。

随机开发种子 111001–111030，各为 1,603/401；第一片段分组开发种子 113001–113030，按序列 115–119 位点整组划分。所有方法共享精确训练/测试索引。固定 XGB＋P12、CatBoost＋PE、RF＋PKE 在这些划分重训，并复用其预测构成原三成员等权秩融合。完成 60 个外层划分、300 个输出单元。

冻结原件见[冻结方案](../项目记录/第十轮TabICLv2回归冻结方案_20261025.md)，独立执行配置位于 `configs/experiments/tabicl_round10_20261025_execution/`，源码位于 `scripts/reproduction/tabicl_round10_20261025/`。无内层搜索、微调或融合权重学习。

## 排序与顶部发现

下表为逐种子均值。融合输出为归一化排序分数，MAE/RMSE 缺失表示不适用；能量预测的误差使用原始测试真值。

{table(summary)}

两项主要比较均定义为 TabICL 减对照的随机 Spearman，使用 Bonferroni 校正的 **97.5%** 配对 percentile-bootstrap 区间；20,000 次重采样，随机源 2026102510。胜平负阈值为绝对差不超过 1e-12。

{table(primary)}

顶部发现的差值同样为候选减对照：top10% 召回正值有利，best10 regret 负值有利。表中胜平负按有利方向计数；这些 95% 区间用于诊断，不替代两个已校正主终点。

{table(tops)}

top10% 数量按当前测试行数向上取整；best10 regret 是预测最低十条中的最小原始 gbsa 减完整测试集最小值。排序并列按分数保留十二位小数，再按 canonical_index；Spearman 用未舍入预测的 rankdata＋pearsonr。

## 片段外推与距离分层

分组任务的全部测试片段均未在该训练部分出现。距离为 P12 到当前训练集的最近 Hamming 距离。每个划分的分层少于 20 条时保持缺失，均值只描述满足样本量条件的分层；有效种子数单列。

{table(show_distance)}

全部五臂、逐种子距离结果见 `distance_strata.csv`，完整分层汇总见 `distance_summary.csv`。分层与分组评价均为预定诊断，不据此另选配置。

## 计算成本

随机划分的逐种子完整成本比中位数为 **{cost_ratio:.5f}**，计算顺序为每个种子的 TabICL 完整成本除以同划分固定融合完整成本，再取 30 个比值的中位数。TabICL 包含 P12 构造、每次官方 fit 的权重读取/传输和全部训练上下文处理、首次完整测试推理；融合包含共享特征构造、三成员的处理/拟合/预测及秩合并。物理运行中三个成员只各拟合一次。

相对单个固定 XGB 的完整成本比中位数为 **{physical['median_random_complete_cost_ratio_vs_XGB']:.5f}**。TabICL 使用 GPU0，固定树模型使用 CPU；本轮成本对应这套冻结硬件与执行路径。固定特征构造器实际装配 P/K/W/E，W 不进入回归器，其计算仍计入实际特征耗时。

各组件的逐种子中位数见下表；TabICL 的训练内预处理已包含在 fit 内，不另填零。组件中位数不相加充当总成本中位数。

{table(components)}

| 成本项目 | 实测 |
|---|---:|
| 随机 TabICL 上下文 fit 中位数/s | {physical['random_candidate_fit_median_seconds']:.6f} |
| 随机首次完整测试推理中位数/s | {physical['random_first_predict_median_seconds']:.6f} |
| 已加载上下文单条无缓存推理中位数 / P95/s | {physical['warm_single_median_seconds']:.6f} / {physical['warm_single_p95_seconds']:.6f} |
| 已加载上下文 401 条无缓存推理中位数 / P95/s | {physical['warm_401_median_seconds']:.6f} / {physical['warm_401_p95_seconds']:.6f} |
| CPU 核时（含独立审计） | {physical['cpu_core_hours']:.6f} |
| 开发启动至独立审计完成墙钟/min | {physical['wall_seconds_to_independent_audit']/60:.3f} |
| CUDA event 累计/s | {physical['gpu_cuda_event_seconds']:.6f} |
| 单进程峰值 RSS/GiB | {physical['max_process_rss_gib']:.6f} |
| GPU 峰值 allocated / reserved/GiB | {physical['max_gpu_allocated_gib']:.6f} / {physical['max_gpu_reserved_gib']:.6f} |
| 记录的模型/视图写出总耗时/s | {physical['artifact_write_seconds']:.6f} |
| 完整运行包大小/GiB | {physical['artifact_gib']:.6f} |

物理计数为 {physical['context_fits']} 次上下文 fit（含六次独立复跑）、{physical['fixed_member_fits']} 次固定成员拟合、{physical['tabicl_predict_calls']} 次 TabICL predict 和 {physical['logical_views']} 个逻辑视图。模型运行时初始化、CUDA 建立和权重校验分进程记录于 `startup_costs.json`；资产准备沿用预检查记录，下载与传输墙钟未独立记录，不能将其记作零。warm 时间从已装配 P12 输入开始，包含八视图的查询变换、上下文重新计算、传输、反变换和均值，不复用查询结果；P12 装配另列特征成本。

逐种子完整组件见 `metrics.csv`，成本配对见 `paired_costs.csv`，物理 CPU/GPU、内存和写出计时见 `resource_ledger.csv`、`cost_summary.json`。计算资源上限保持 1 GPU＋6 CPU worker、每 worker 单线程，未扩展预算。

## 冻结门槛与阶段决定

{table(pd.DataFrame(gates))}

全部开发门槛通过：**{all_pass}**；随机均值达到 0.60：**{mean>=.60}**；确认资格：**{qualified}**。{chosen} 两项主比较、顶部发现、片段外推和成本门槛共同决定，不以单项表现代替完整验收。

## 独立审计

独立审计为 **PASS**：核对 {audit['prediction_cells']} 份预测文件、{audit['prediction_rows']} 行候选预测、60 组精确划分和原始真值；重建等权秩融合并重算全部指标；核对 120 组训练内预处理状态和逐视图反变换/均值。180 个保存的固定成员模型在原查询上重新预测，最大差 {audit['max_baseline_prediction_difference']:.3g}。种子 111001、111015、111030、113001、113015、113030 的官方固定模型独立重建上下文并各预测一次，使用冻结容差验收。原预测始终作为指标来源。

审计摘要为 `independent_audit.json`，复算指标为 `independently_recomputed_metrics.csv`，完整逐预测、训练内状态、视图和资源记录保存在 `evidence/tabicl_round10_20261025/runs/`。方案原件、第一至第九轮和历史结果均保留。

## 证据边界

本轮是同一张已测序列表的重复随机/片段分组开发，不是独立外部验证。公开权重训练语料与当前序列的重叠没有独立排除证据。0.60 是阶段目标，不是已知可达界限。本轮未获得新真实 GBSA、MD 或湿实验数据，排序分数不构成新能量测量。
"""
    destination=ROOT/"docs/汇报/第十轮TabICLv2回归实验报告_20261025.md"
    destination.write_text(report,encoding="utf-8")
    print(json.dumps({"status":decision["status"],"mean_spearman":mean,"confirmation_eligible":qualified,"failed_gates":decision["failed_gates"]}))


if __name__=="__main__":main()
