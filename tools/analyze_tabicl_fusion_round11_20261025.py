"""Frozen two-flow paired results, complete costs and Chinese development report."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.reproduction.tabicl_fusion_round11_20261025.common import ID,ARMS,plan,paired,gates,eligible,save_csv,save_json
REPORT=ROOT/"reports"/ID/"execution"
RUNS=ROOT/"evidence"/ID/"runs"


def table(frame):return frame.to_markdown(index=False,floatfmt=".5f")


def main():
    audit=json.loads((REPORT/"independent_audit.json").read_text(encoding="utf-8"))
    if audit["status"]!="PASS" or audit["prediction_cells"]!=420:raise ValueError("complete_420_prediction_audit_required")
    frozen=plan();derived=pd.read_csv(REPORT/"independently_recomputed_metrics.csv",float_precision="round_trip")
    original=pd.concat([pd.read_csv(RUNS/f"{ID}_development_{phase}/metrics.csv",float_precision="round_trip") for phase in ("random","motif")],ignore_index=True)
    if len(derived)!=420 or len(original)!=420:raise ValueError("complete_development_required")
    frame=derived.merge(original.drop(columns=[key for key in ("spearman","top10_recall","best10_regret","mae","rmse") if key in original]),on=["phase","seed","recipe_id"],validate="one_to_one")
    save_csv(REPORT/"metrics.csv",frame)
    summary=frame.groupby(["phase","recipe_id"],sort=False).agg(seeds=("seed","size"),spearman=("spearman","mean"),
        top10_recall=("top10_recall","mean"),best10_regret=("best10_regret","mean"),mae=("mae","mean"),rmse=("rmse","mean"),
        median_complete_seconds=("total_seconds","median")).reset_index()
    save_csv(REPORT/"summary.csv",summary)
    pairs=[];lookup={};cost_rows=[]
    for phase in ("random","motif"):
        current=frame[frame.phase==phase]
        for candidate in ("F_TX","F_T3"):
            for control in ("T_TABICL","B_FUSION","B_XGB"):
                for endpoint in ("spearman","top10_recall","best10_regret"):
                    pivot=current.pivot(index="seed",columns="recipe_id",values=endpoint).sort_index()
                    primary=phase=="random" and control=="T_TABICL" and endpoint=="spearman"
                    result=paired((pivot[candidate]-pivot[control]).to_numpy(),.975 if primary else .95)
                    if endpoint=="best10_regret":result["wins"],result["losses"]=result["losses"],result["wins"]
                    row={"phase":phase,"candidate":candidate,"baseline":control,"metric":endpoint,"primary":primary,
                        "delta_definition":"candidate_minus_baseline","positive_delta_better":endpoint!="best10_regret",**result}
                    pairs.append(row);lookup[phase,candidate,control,endpoint]=row
                pivot=current.pivot(index="seed",columns="recipe_id",values="total_seconds").sort_index()
                for seed,row in pivot.iterrows():cost_rows.append({"phase":phase,"seed":seed,"candidate":candidate,"baseline":control,
                    "candidate_complete_seconds":row[candidate],"baseline_complete_seconds":row[control],"ratio":row[candidate]/row[control]})
    pair_table=pd.DataFrame(pairs);costs=pd.DataFrame(cost_rows)
    save_csv(REPORT/"paired_results.csv",pair_table);save_json(REPORT/"paired_results.json",{"comparisons":pairs})
    save_csv(REPORT/"paired_costs.csv",costs)
    ratio_summary=costs.groupby(["phase","candidate","baseline"],sort=False).agg(median_seedwise_ratio=("ratio","median")).reset_index()
    save_csv(REPORT/"cost_ratio_summary.csv",ratio_summary)
    cost_components=frame.groupby(["phase","recipe_id"],sort=False).agg(feature_median_seconds=("feature_seconds","median"),
        members_median_seconds=("member_seconds","median"),rank_median_seconds=("rank_seconds","median"),
        complete_median_seconds=("total_seconds","median"),warm401_median_seconds=("warm_full401_seconds","median"),
        warm401_p95_seconds=("warm_full401_seconds",lambda x:x.quantile(.95))).reset_index()
    save_csv(REPORT/"cost_components.csv",cost_components)
    decisions={};all_gates=[];mean_intervals={}
    for candidate in ("F_TX","F_T3"):
        random={endpoint:lookup["random",candidate,"T_TABICL",endpoint] for endpoint in ("spearman","top10_recall","best10_regret")}
        motif={endpoint:lookup["motif",candidate,"T_TABICL",endpoint] for endpoint in ("spearman","top10_recall","best10_regret")}
        rows=frame[(frame.phase=="random")&(frame.recipe_id==candidate)]
        ratio=float(costs[(costs.phase=="random")&(costs.candidate==candidate)&(costs.baseline=="B_FUSION")].ratio.median())
        gate_rows=gates(random,motif,ratio,float(rows.warm_full401_seconds.median()),True)
        mean=float(rows.spearman.mean());rng=np.random.default_rng(2026102511)
        interval=np.quantile(rows.spearman.to_numpy()[rng.integers(0,30,(20000,30))].mean(1),[.025,.975]).tolist()
        mean_intervals[candidate]=interval
        decisions[candidate]={"random_mean_spearman":mean,"mean_95_ci":interval,"development_gates_pass":all(r["pass"] for r in gate_rows),
            "confirmation_eligible":eligible(gate_rows,mean),"failed_gates":[r["criterion"] for r in gate_rows if not r["pass"]],
            "median_random_complete_seconds":float(rows.total_seconds.median()),"gates":gate_rows}
        all_gates.extend({"candidate":candidate,**row} for row in gate_rows)
    qualifying=[name for name,row in decisions.items() if row["confirmation_eligible"]]
    selected=None
    if len(qualifying)==1:selected=qualifying[0]
    elif len(qualifying)==2:
        a,b=qualifying
        if abs(decisions[a]["random_mean_spearman"]-decisions[b]["random_mean_spearman"])>.001:
            selected=max(qualifying,key=lambda name:decisions[name]["random_mean_spearman"])
        elif abs(decisions[a]["median_random_complete_seconds"]-decisions[b]["median_random_complete_seconds"])>1e-12:
            selected=min(qualifying,key=lambda name:decisions[name]["median_random_complete_seconds"])
        else:selected="F_TX"
    decision={"status":"COMPLETE_DEVELOPMENT_CONFIRMATION_ELIGIBLE" if qualifying else "COMPLETE_NO_PROMOTION",
        "candidates":decisions,"eligible_workflows":qualifying,"confirmation_priority":selected,"confirmation_started":False,
        "confirmation_authorized":False,"algorithm_stage_authorized":False,"scheduled_monitoring_created":False,
        "primary_comparison_family_size":2,"adjusted_interval_level":.975,"mean_entry":.60,
        "current_mainline":"fixed_XGB_P12_and_original_three_member_equal_rank_fusion","stage":"surrogate_model",
        "same_table_repeated_splits":True,"external_validation":False,"independent_audit":"PASS"}
    save_json(REPORT/"stage_decision.json",decision);save_csv(REPORT/"gates.csv",pd.DataFrame(all_gates))
    strata=pd.read_csv(REPORT/"distance_strata.csv")
    distance_summary=strata.groupby(["phase","recipe_id","distance"],sort=False,dropna=False).agg(
        available_seeds=("spearman","count"),mean_rows=("n_test","mean"),spearman=("spearman","mean"),
        top10_recall=("top10_recall","mean"),best10_regret=("best10_regret","mean")).reset_index()
    save_csv(REPORT/"distance_summary.csv",distance_summary)
    ledgers=[]
    for run in RUNS.glob(ID+"_*"):
        for path in (run/"checkpoints").glob("*_resource*.json"):
            row=json.loads(path.read_text());row.update(run_id=run.name,file=path.name);ledgers.append(row)
    save_csv(REPORT/"resource_ledger.csv",pd.DataFrame(ledgers))
    physical={"cpu_core_hours":sum(r.get("cpu_seconds",0) for r in ledgers)/3600,"gpu_cuda_event_seconds":sum(r.get("gpu_elapsed_seconds",0) for r in ledgers),
        "wall_minutes_to_audit":audit["wall_seconds_to_audit"]/60,"artifact_gib":audit["resource_totals"]["artifact_bytes"]/2**30,
        "context_fits":sum(r.get("context_fits",0) for r in ledgers),"tree_fits":sum(r.get("tree_fits",0) for r in ledgers),
        "tabicl_predict_calls":sum(r.get("predict_calls",0) for r in ledgers),"logical_views":sum(r.get("logical_views",0) for r in ledgers),
        "tree_predict_calls":sum(r.get("tree_predict_calls",0) for r in ledgers),
        "peak_rss_gib":max(r.get("peak_rss_gib",0) for r in ledgers),"peak_allocated_gib":max(r.get("peak_allocated_gib",0) for r in ledgers),
        "peak_reserved_gib":max(r.get("peak_reserved_gib",0) for r in ledgers),"artifact_write_seconds":sum(r.get("artifact_write_seconds",0) for r in ledgers),
        "runtime_setup":[r for r in ledgers if r["file"]=="startup_resource.json"],"workers_max":7,
        "weight_updates":0,"inner_selection_fits":0,"cost_ratios":"median of per-seed complete candidate/control ratios; all required members charged",
        "download_transfer_seconds":None,"asset_policy":"cached pinned round10 public source and weight reused; no new download"}
    save_json(REPORT/"cost_summary.json",physical)
    primary=pair_table[pair_table.primary][["candidate","mean","median","ci_low","ci_high","wins","ties","losses"]]
    top=pair_table[(pair_table.baseline=="T_TABICL")&(pair_table.metric!="spearman")][["phase","candidate","metric","mean","ci_low","ci_high","wins","ties","losses"]]
    motif=pair_table[(pair_table.phase=="motif")&(pair_table.baseline=="T_TABICL")&(pair_table.metric=="spearman")][["candidate","mean","ci_low","ci_high","wins","ties","losses"]]
    evidence=distance_summary[distance_summary.recipe_id.isin(["T_TABICL","F_TX","F_T3"])][["phase","recipe_id","distance","available_seeds","mean_rows","spearman","top10_recall","best10_regret"]]
    qualifications=pd.DataFrame([{"candidate":name,"random_mean_spearman":row["random_mean_spearman"],"development_gates_pass":row["development_gates_pass"],"mean_at_least_060":row["random_mean_spearman"]>=.6,"confirmation_eligible":row["confirmation_eligible"]} for name,row in decisions.items()])
    mainline="确认资格及优先流程已记录，本次不启动确认。" if qualifying else "本轮无流程获得确认资格，保留固定 XGB＋P12 与原三成员等权秩融合主线。"
    control_mean=float(summary[(summary.phase=="random")&(summary.recipe_id=="T_TABICL")].spearman.iloc[0])
    ranking_conclusion="两个随机主比较的校正区间均在零以下，两个固定等权流程没有带来相对 TabICL 的排序收益。" if all(lookup["random",name,"T_TABICL","spearman"]["ci_high"]<0 for name in ("F_TX","F_T3")) else "主要比较按冻结的校正配对区间和收益门槛判定。"
    tabicl_ratios={name:float(ratio_summary[(ratio_summary.phase=="random")&(ratio_summary.candidate==name)&(ratio_summary.baseline=="T_TABICL")].median_seedwise_ratio.iloc[0]) for name in ("F_TX","F_T3")}
    text=f"""# 第十一轮：TabICL 与树模型互补融合开发结果

同划分 TabICL 单模型的随机平均 Spearman 为 **{control_mean:.6f}**，二成员 F_TX 为 **{decisions['F_TX']['random_mean_spearman']:.6f}**，四成员 F_T3 为 **{decisions['F_T3']['random_mean_spearman']:.6f}**。相对 TabICL 的平均配对增益分别为 **{lookup['random','F_TX','T_TABICL','spearman']['mean']:+.6f}**、**{lookup['random','F_T3','T_TABICL','spearman']['mean']:+.6f}**。{ranking_conclusion} {mainline}

状态为 `{decision['status']}`。本批完成 30 个随机与 30 个第一片段分组划分、420 个输出，逐预测和固定成员独立审计 PASS。所有证据属于同表重复划分，当前仍停留在代理模型阶段。

## 固定流程与执行

数据为当前 `fad_latest_20261021` 的 2,004 条唯一 149 nt RNA，目标独立 gbsa 最小化。P12 为 115–119、133–139 位点的 48 列 A/C/G/U one-hot。四个成员保持第十轮源码、特征、参数和权重：TabICLv2＋P12、XGB＋P12、CatBoost＋PE、RF＋PKE。

TabICL 官方源码提交 `c91f00df184a5097e584cb376f7e699e9f3444c4`、包版本 2.2.0、回归权重 `tabicl-regressor-v2-20260212.ckpt`、权重仓库版本 `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`。八视图 none/power、latin、FP32、关闭 TF32/AMP/FA3、`kv_cache=False`、输出反变换均值保持不变，无梯度更新。

对完整查询集合，先按候选 ID 对齐每个成员原始预测，令 `r_m=rankdata(p_m,method="average")/n_query`。F_TX＝(r_TabICL＋r_XGB)/2；F_T3＝(r_TabICL＋r_XGB＋r_CatBoost＋r_RF)/4。原融合＝(r_XGB＋r_CatBoost＋r_RF)/3。四成员直接均分四个成员，TabICL 八视图先形成一个原尺度均值，不另充八个成员。三个融合均为排序分数，没有能量 MAE/RMSE。

随机种子 121001–121030，训练/测试为 1,603/401；分组种子 123001–123030，按 115–119 片段整组划分。全部成员同划分重新建立，只在当前训练部分拟合预处理；无历史拟合或查询预测缓存复用，无调参或新融合权重学习。

[冻结原件](../项目记录/第十一轮TabICL与树模型互补融合冻结方案_20261025.md)保持原样。执行源码位于 `scripts/reproduction/{ID}/`，可执行配置位于 `configs/experiments/{ID}_execution/`，所有训练与六种子复跑均经 `scripts/run_experiment.py`、nohup 和逐单元检查点完成。资源上限为 1 GPU 模型进程＋6 CPU 树模型 worker。

## 排序及两个校正主比较

下表为逐种子均值；能量误差仅用于四个能量成员，缺失不填零。

{table(summary)}

两个主要比较均为候选减 TabICL 的随机测试 Spearman。统一使用双侧 **97.5% Bonferroni 配对 percentile-bootstrap 区间**、20,000 次共同重采样，随机源 2026102511。胜平负以 |差|≤1e-12 为平。

{table(primary)}

候选的均值边际 95% 区间：F_TX [{mean_intervals['F_TX'][0]:.6f}, {mean_intervals['F_TX'][1]:.6f}]；F_T3 [{mean_intervals['F_T3'][0]:.6f}, {mean_intervals['F_T3'][1]:.6f}]。这些均值区间不替代已校正配对比较，0.60 入口仍针对算术均值。

相对原融合及固定 XGB 的共同参照结果保存在 `paired_results.csv`，没有扩展主比较族或用于重新选择系数。

## 顶部发现、片段外推与距离

top10% 召回采用当前评价集合大小的 10% 向上取整；best10 regret 为预测最低十条中的最低原始 gbsa 减当前测试最优值。排序并列沿用十二位小数与 canonical_index，Spearman 保留未舍入预测。下表差值均为候选减 TabICL；召回正值有利，regret 负值有利，胜平负按有利方向计数。95% 区间为预定诊断。

{table(top)}

随机 top10% 召回的平均差分别为 {lookup['random','F_TX','T_TABICL','top10_recall']['mean']:+.6f}、{lookup['random','F_T3','T_TABICL','top10_recall']['mean']:+.6f}，两者的诊断区间均跨零。best10 regret 均值分别增加 {lookup['random','F_TX','T_TABICL','best10_regret']['mean']:.6f}、{lookup['random','F_T3','T_TABICL','best10_regret']['mean']:.6f}；大部分种子为真实平局，胜平负与区间保留在表中。顶部结果没有替代随机排序主终点的晋级作用。

第一片段整组外推的 Spearman 配对结果为：

{table(motif)}

以下距离是在 P12 上到当前训练集的最近 Hamming 距离。融合先在完整外层测试集合构建，再取距离层；不在层内重新计算成员秩。每层少于 20 条时保留缺失，并列出有效种子数。

{table(evidence)}

全部七臂分层、能量误差及逐种子结果见 `distance_summary.csv`、`distance_strata.csv` 和 `metrics.csv`。

## 完整成本

下表分别给出组件与完整流程逐种子中位数，warm 列只对随机阶段报告。组件中位数不能直接相加替代完整成本中位数。

{table(cost_components)}

F_TX 承担 TabICL 与 XGB 的全部特征、预处理、建立/拟合及预测成本；F_T3 承担四个成员全部成本。共同 P12 在每个逻辑流程计一次，PE/PKE 的冻结块构造计一次，块拼接逐项计入。P12 的规范计时取该种子 GPU 调度侧实际构造记录，在所有需要 P12 的逻辑流程中一致使用；CPU 侧另一次实际装配保留在物理资源账中。固定生成器产生的 W 未入模型，其计算仍计入实际特征时间。

每种子物理上只建立四个成员并共享预测；逻辑上没有因共享而免去或摊薄任何必需成员。成本比均为**先逐种子相除，再取中位数**：

{table(ratio_summary)}

相对 TabICL，F_TX 的随机完整成本中位比为 **{tabicl_ratios['F_TX']:.5f}**，F_T3 为 **{tabicl_ratios['F_T3']:.5f}**。四成员方案相对原三成员成本接近，但相对单 TabICL 的成本明显增加；本轮两个固定组合均未以排序收益抵消这项代价。

warm 401 从原始 149 nt 查询开始，重新装配特征，各成员 transform/predict 一次；TabICL 完整八视图且无 KV 或查询结果缓存。融合 warm 由本次物理调用的必需成员完整计时、特征及单独秩合并组成，不重复前向，也不把其他成员视为零成本。成员可在不同进程计时，逻辑总成本为必要组件之和，排队与模型存储 I/O 另列。

| 资源 | 实测 |
|---|---:|
| CPU 核时，含独立审计 | {physical['cpu_core_hours']:.6f} |
| CUDA event 累计/s | {physical['gpu_cuda_event_seconds']:.6f} |
| 启动至独立审计完成墙钟/min | {physical['wall_minutes_to_audit']:.3f} |
| 峰值 RSS/GiB | {physical['peak_rss_gib']:.6f} |
| GPU allocated / reserved 峰值/GiB | {physical['peak_allocated_gib']:.6f} / {physical['peak_reserved_gib']:.6f} |
| 保存模型/视图写出累计/s | {physical['artifact_write_seconds']:.6f} |
| 完整运行包/GiB | {physical['artifact_gib']:.6f} |

物理计数为 {physical['context_fits']} 次 TabICL 上下文建立（含六次预定独立复跑）、{physical['tree_fits']} 次树模型拟合、{physical['tabicl_predict_calls']} 次 TabICL predict、{physical['logical_views']} 个逻辑视图、{physical['tree_predict_calls']} 次树模型预测（含 warm 与保存模型审计）。初始化、CUDA、资产校验与全部单元成本见 `resource_ledger.csv`、`cost_summary.json`，逐种子逻辑成本比见 `paired_costs.csv`。缓存公开资产沿用第十轮，没有新下载；历史传输墙钟未独立记录，未填作零。

## 门槛、资格与阶段决定

各候选独立应用冻结的收益、顶部、外推和成本规则，完整性要求覆盖全部 420 个输出。

{table(pd.DataFrame(all_gates))}

{table(qualifications)}

{mainline} 本次确认启动状态为 **False**，算法实验与监控启动状态均为 **False**。资格与优先级只按冻结流程判定，没有根据结果追加成员、换权重、修改预算或门槛。

## 独立审计与材料

独立审计 **PASS**：核对 {audit['prediction_cells']} 份逐预测文件、{audit['prediction_rows']} 行候选预测、60 个精确划分、原始真值与距离；重新从四个成员构建三个秩融合，再复算全部指标。逐项核验冷/热完整流程的全成员成本归属。120 组 TabICL 训练内预处理状态和八视图反变换/均值验收通过；180 个保存的树模型重新预测，最大差 {audit['max_baseline_prediction_difference']:.3g}。

121001、121015、121030、123001、123015、123030 的官方 TabICL 上下文独立重建后各预测一次，按冻结容差验收，原预测仍为评价来源。成员与标签隔离检查复用第十轮 PASS，新融合、候选对齐、全成本及判定规则检查在正式启动前通过。

完整包位于 `evidence/{ID}/runs/`；独立摘要为 `independent_audit.json`，复算指标为 `independently_recomputed_metrics.csv`，配对与资格独立复核为 `summary_audit.json`，阶段决定为 `stage_decision.json`。

## 证据边界

这些是同一张已有 GBSA 序列表的重复划分，不是独立外部验证。只有两个预定等权公式接受检验，不代表所有融合权重或组成的最优性。排序分数不是新能量测量；本轮没有新增真实 GBSA、MD 或湿实验。成本对应 GPU0 的 TabICL 与 CPU 树模型的固定执行路径，不能解释为同硬件复杂度比较；0.60 仍是阶段入口，不是可达性结论。
"""
    destination=ROOT/"docs/汇报/第十一轮TabICL与树模型互补融合实验报告_20261025.md"
    destination.write_text(text,encoding="utf-8")
    print(json.dumps({"status":decision["status"],"candidates":{name:{k:r[k] for k in ('random_mean_spearman','development_gates_pass','confirmation_eligible','failed_gates')} for name,r in decisions.items()},"confirmation_started":False}))


if __name__=="__main__":main()
