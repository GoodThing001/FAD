"""Write the Chinese interpretation of the completed saved-prediction analysis."""
from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/ksite_saved_rank_diagnostic_20261110"
REPORT = ROOT / "docs/汇报/K_SITE与P_B排序分层诊断及下一步方案_20261110.md"


def link(name, filename):
    return f"[{name}]({(OUT / filename).as_posix()})"


def table(frame, columns, names, formats):
    lines = ["| " + " | ".join(names) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame.iterrows():
        values = []
        for column, formatter in zip(columns, formats):
            value = row[column]
            values.append("—" if pd.isna(value) else formatter(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    extra = json.loads((OUT / "support_extension.json").read_text(encoding="utf-8"))
    strata = pd.read_csv(OUT / "strata_summary.csv")
    distance = strata[strata.task.eq("OLD") & strata.field.eq("distance")]
    cover = strata[strata.task.eq("OLD") & strata.field.eq("coverage")]
    families = pd.read_csv(OUT / "OLD_A_family_descriptive_intervals.csv")
    family_selected = families[families.A.isin(["ACCUC", "ACCGG", "UUUGG", "AAAAG"])]
    family_selected = family_selected.sort_values("contribution", ascending=False)
    detail = strata[strata.field.eq("distance_coverage") & strata.task.eq("OLD")]
    q = pd.read_csv(OUT / "query_rank_records.csv.gz")
    old = q[q.task.eq("OLD")]
    by_seq = old.groupby("candidate_id").loss_P_B.mean()
    equal_weight_top_share = by_seq.nlargest(201).sum() / by_seq.sum()
    f4 = lambda v: f"{v:.4f}"
    f6 = lambda v: f"{v:+.6f}"
    pct = lambda v: f"{v:.2%}"
    output = []
    for task in summary["tasks"]:
        output.append(dict(task=task["task"], **task["mean_sp"], gain_K=task["gain_K"],
                           gain_shared=task["gain_K_shared"]))
    global_table = table(pd.DataFrame(output), ["task", "P_B", "K_SITE", "K_SHARED", "gain_K", "gain_shared"],
        ["任务", "P_B Sp", "K_SITE Sp", "K_SHARED Sp", "K_SITE−P_B", "K_SITE−K_SHARED"],
        [str, f4, f4, f4, f6, f6])
    distance_table = table(distance, ["level", "appearance_fraction", "within_sp_P_B", "within_sp_K_SITE", "within_sp_delta", "contribution_K"],
        ["最近训练距离", "测试出现占比", "层内P_B Sp", "层内K_SITE Sp", "层内差", "对总体ΔSp贡献"],
        [str, pct, f4, f4, f6, f6])
    cover_table = table(cover, ["level", "appearance_fraction", "within_sp_P_B", "within_sp_K_SITE", "contribution_K", "P_rank_loss_share"],
        ["覆盖", "测试出现占比", "层内P_B Sp", "层内K_SITE Sp", "对总体ΔSp贡献", "P_B秩损失占比"],
        [str, pct, f4, f4, f6, pct])
    family_table = table(family_selected, ["A", "unique_sequences", "contribution", "low", "high"],
        ["A片段", "独立测试序列数", "对总体ΔSp贡献", "描述区间下界", "描述区间上界"],
        [str, lambda v: str(int(v)), f6, f6, f6])
    low_coverage = detail[detail.level.eq("2|A_only")].iloc[0]
    wall = summary["wall_seconds"] + extra["wall_seconds"]
    cpu = summary["cpu_seconds"] + extra["cpu_seconds"]
    text = f"""# K_SITE与P_B排序分层诊断及下一步方案

P_B继续保留。K_SITE学到了有用的位点差异，但没有形成可替换P_B的稳定区域优势。若目标是把OLD Spearman从0.5185推向0.60，下一笔新增标签预算优先用于已有难点附近的B片段局部突变组合；暂时不能补标签时，方法研究只保留一个小范围、可停止的备选，不继续扩展模型排行榜。

这是一项保存预测的事后诊断，已完成。源任务为`spearman_sequence_research_20261109_r1`，读取P_B、K_SITE、K_SHARED共270份已有预测，涵盖OLD、NEW、A_GROUP各30个划分。全部使用D0 2004条与N 900条既有标签，活动数据仍为`fad_latest_20261021`。本次新增拟合、模型预测、测量均为0。

## 核心结论

{global_table}

K_SITE相对共享核的OLD提升为0.011488，但相对P_B仍下降0.018316。三任务中没有一个总体胜出。此前不同批次的0.515、0.519等数值来自不同划分，本次归因全部采用当前七臂任务的同划分预测。

OLD的2,406,000次非并列样本对比较中，P_B错序767,821次，K_SITE错序784,800次。K_SITE纠正111,022次，同时新增128,001次，净增16,979次错序。错序率从31.9128%变为32.6185%。两者共同错序656,799次，占P_B全部错序的85.54%；两模型预测排序的平均Spearman为0.9442。

这些是30个重复划分中的样本对出现次数，不是240万份独立实验。模型高度同序而共同错误多，不能把简单切换核或平均两模型当作已经有证据的0.60路线。

## K_SITE在哪些排序上有帮助

**位点异质性主要改善了距离2、3的推广。** K_SITE相对K_SHARED的总体Sp增量中，距离2贡献+0.006420、距离3贡献+0.005126，距离1贡献−0.000059，三项加总为+0.011488。这支持保留“不同位点的替换具有不同迁移强度”这一建模认识。

**存在局部正向信号，但规模和稳定性不足。** OLD中最近训练距离2且A、B片段分别已见的层，占7.96%的测试出现；层内Sp从0.4733增至0.4793，差+0.005927，对总体Sp贡献仅+0.000825。该贡献的描述性序列聚类区间为[−0.002619,+0.004587]，不能据此制定可靠的覆盖分流规则。

OLD中两个测试序列彼此只差一个设计位点的比较，只有159次出现、96个独立序列对。P_B错序69次，K_SITE错序56次，纠正24次、新增11次。按独立序列对先取平均，错序率为42.01%和35.59%，18对改善、9对变差、69对平均错序率不变。这个信号适合提出单突变局部排序假设，样本规模不足以证明总体收益。测试序列之间的距离与它们到训练集的距离是两件事。

在A片段家族上，ACCUC和ACCGG有正贡献，UUUGG和AAAAG有较大负贡献。

{family_table}

家族表是事后定位，区间没有对24个家族作多重比较校正。不能用这些名称直接选择模型、再把同一批测试表现当作新的泛化收益。各家族贡献衡量它们在全测试排名中的误差变化，不等同于家族内部的Sp。

## 还输在哪些区域

近邻距离是在12个设计位点上，测试序列到当前划分真实训练序列的最小Hamming距离。OLD的距离范围为1至3。

{distance_table}

三个主要距离层的平均层内Sp均低于P_B。距离1层的退步说明问题并非只发生在远离训练数据时；距离3层对总体差距贡献−0.009332，是0.018316总差距的约51.0%。不同层的层内Sp不能按人数加权重建总体Sp，右侧的秩损失贡献可以相加。

{cover_table}

OLD中每次测试的A片段都已在训练中出现。A+B表示两个片段分别出现过，可能属于不同训练序列，并不表示完整A×B组合已经测过。A_only表示只有A片段已见。

A_only占86.39%的测试出现，承担87.51%的P_B秩损失和89.73%的K_SITE相对退步。它既是样本主体，也是主要未解决区域；损失占比与样本占比相近，因此不能把这个表解释成“B未见导致了87.51%的错误”。距离2且只有A已见这一层，占{low_coverage.appearance_fraction:.2%}的测试出现，承担{low_coverage.P_rank_loss_share:.2%}的P_B秩损失，是优先研究局部组合效应的覆盖区域。

![OLD近邻与片段覆盖分层]({(OUT/'OLD_distance_coverage.png').as_posix()})

NEW在距离4及以上、或A已见而B未见的层有很小正向均值，但贡献区间均跨0。A_GROUP的所有测试A均未见，K_SITE在B已见层的层内Sp为0.3258，P_B为0.3726；该层贡献−0.009288，占其总体−0.009853差距的约94.3%。A_GROUP的大部分测试B也未见，二者在该层接近，不能从这一点推断K_SITE擅长新A泛化。完整分层见{link('分层汇总','strata_summary.csv')}。

## 共同难点意味着什么

OLD中有13,212个独立序列对在至少5个划分同时进入测试。其中3,129对被两个模型共同错排至少80%的次数，1,866对的真实GBSA差达到3个原表单位。这些阈值只用于描述反复错序，不代表已知测量噪声或统计显著性。

在这1,866对中，899对至少80%的测试出现都有距离不超过2的训练近邻；1,252对至少80%的出现中，两端B片段均未被训练覆盖。再严格要求“两端距离≤2，且两端各自A、B片段都已见”，仍有20对持续错序。上述集合可以重叠。

因此，现有证据同时支持两点：局部完整片段和组合覆盖有缺口，单靠距离近也不能保证排序学对。无法只凭保存预测把剩余误差分成确定的“缺标签比例”“表示比例”或“噪声比例”。20对严格覆盖后的共同错序也不证明存在不可学习的噪声上限。

已有记录中的一个例子为`new20261021_0202`与`new20261021_1067`，真实差14.484个原表单位，6次共同测试中P_B错5次、K_SITE错6次，5次符合上述严格覆盖条件。{link('严格覆盖仍反复错序的20对','OLD_supported_persistent_errors.csv')}保存了全部例子；{link('K_SITE反复纠正的例子','examples_OLD_K_repairs.csv')}与{link('K_SITE新增错序的例子','examples_OLD_K_breaks.csv')}用于核对改善和代价。

对每个独立序列先平均其已有测试秩损失后，损失最高的约10%序列占总平均秩损失的{equal_weight_top_share:.2%}。它支持聚焦少数局部难点，但这是看过真值后的定位，不是已经验证的主动学习选样器。

## 对900条数据的重新定位

本次OLD有12,030次测试出现、2,002条不同原序列。N900比原D0训练子集提供更近邻的仅134次，占1.11%，涉及42条原序列；9.58%为同距离，89.30%更远。这个统计只衡量最近邻改善，不能等同于900条对模型的全部作用。

900条改善新域覆盖和局部旧域排序是不同目标。已有新增标签可以帮助学习更宽的A片段分布，却未必在某个既有B序列旁提供成套单、双突变对照。因此，下一批若允许少量标签，应该补“同背景下的局部变化”，不复制上一批的广域铺开，也不以预测GBSA最低作为唯一选择标准。

## 具体推进方案

**优先级判断**：当前P_B成本和精度均优于K_SITE，主流程不换。若重新开放少量标签预算，优先做局部组合标签试点。若近期仍不能新增标签，只允许一个方法备选验证其具体假设。两条路线都不预期一次补足0.0815。

### 有少量标签条件时，先做64条局部试点

建议把64条分成48条训练补充和16条事先隔离的盲查序列。这是待授权设计规模，本次没有生成候选或提交计算。

1. 从8个已有、标签有效的锚点建立局部邻域，跨至少4个A家族；优先覆盖B未见、重复错序负担较高的区域，同时保留部分模型分歧较小的对照邻域。锚点选择不得只按预测能量低，也不得只按两模型分歧大，因为多数错误是共同错误。
2. 每个锚点保留完整149nt骨架和A片段，固定3个B位点及每个位点的一种替换。测3条单突变和3条两两双突变，共6条，8个邻域共48条。已有锚点是真实标签，构成基线；不同邻域合计覆盖133–139的全部7个位点，而不是只盯着核参数较大的134位。
3. 每个邻域另隔离2条未测序列作盲查，共16条。其标签不得进入训练、位点选择或参数选择；更新前后流程的预测均须在揭示这16条真值前保存。可选择此前未测的三突变和另一种等距离变体，避免与48条重复。
4. 对每个二位组合计算`gbsa_双突变−gbsa_单突变1−gbsa_单突变2+gbsa_锚点`，直接观察同背景下的非加性差值。它是GBSA标签上的局部互作对照，不直接命名为已验证的结合或折叠物理机制。
5. 48条只回答该局部信息是否改善排序。16条用于方向性盲查和流程判断，不能凭16条宣称总体Sp达到0.60。比较固定P_B补充前后即可，保持表示与模型不变，以免把数据和方法收益混在一起；本次不安排这些拟合或预测。

使用本次看过外测试真值的难点ID选邻域、再回原OLD测试宣称提升，会产生选择适应性。以后若做已有标签的离线选样比较，锚点和位点必须仅由每个外训练折的内层折外误差及覆盖决定。真实试点的16条盲查也只代表这些局部邻域；要支持总体0.60，仍需与应用分布匹配、独立隔离的代表性检验。R100保持原用途，不作为这条路线的训练或选择依据。

64是首轮机制试点的范围，不是推算出的充分样本量。原计算协议、单位、QC和有效返回条件需在真实测量任务中明确；这里不预测真实GBSA费用或节省金额。

### 暂时不能补标签时，只保留一个方法备选

建议备选为**碱基身份相关的Jenga序列核**，与P_B和原K_SITE形成三臂。K_SITE在一个位点对不同碱基替换使用相同的相关衰减，Jenga进一步区分该位点的碱基身份。官方原文及API已有这一机制；这是可检验的建模差异，不是本项目已证明有效的优化，也不能从其他RNA任务的R²增益推算这里的Sp。[EpiK原文](https://elifesciences.org/reviewed-preprints/108964)、[官方Jenga接口](https://epik.readthedocs.io/en/latest/api.html#epik.kernel.JengaKernel)。

已有核记录显示位点相关因子不同，例如OLD中115平均0.9361、117为0.5389、134为0.4864。它们表示该统计核中的迁移关系，不能当作能量贡献；也没有回答同一位点不同替换是否应当同等迁移。Jenga仅用于检验后一个缺口。

待执行方案固定D0+N、原标签尺度、12位输入、精确共享划分。P_B完全不变；两个核固定同一实现提交、匹配初始协方差、相同噪声学习、Adam 0.05及200步末步交付。CPU静态核对先证明初始化匹配和类别语义，不按外测挑初始化、迭代数或碱基子集。

拟议工作量为三任务各30划分、三臂共270份开发预测，另各任务首划分三臂完整冷复跑共9份。合成验收每臂1次拟合、5次合法查询，合计282次拟合/上下文、294次逻辑预测；P_B部分94次上下文、98次预测、784视图，核流程不套用8视图口径。先导为每任务前2个完整划分，共18份，计入270份。

建议新任务独立上限为模型阶段6小时、主动执行8小时、单GPU进程、GPU≤28GiB、RSS≤24GiB、CPU辅助≤2。先导较慢完整单元加25%余量并计入复跑及交付后才能准入。它是规划上限，尚非实测Jenga耗时，也不在本次授权中启动。

唯一候选Jenga须同时达到OLD平均ΔSp≥0.010、配对95%区间下界>0、至少18/30划分获益；NEW、A_GROUP的ΔSp区间下界均≥−0.010，各任务平均top10召回差≥−0.010、best10 regret增加≤0.5原表单位。未通过即停止这条备选，不换其他核继续筛选；通过才提出独立确认预算。新的100次划分仍是固定标签上的稳健性确认，不替代新增盲测。

不建议继续当前高维关系岭、固定残差修正、相邻二碱基追加或这批RNA骨干适配配置。它们已有对应负结果；在当前结果上用家族门控、外测试融合权重或分位数搜索追高Sp，会混淆解释与方法验证。

## 离0.60还有多远，成本是否值得

P_B的OLD均值为0.518519，达到0.60还差0.081481。把每个划分的真值秩和预测秩中心化并归一化至单位长度，则`1−Sp=0.5×两者的平方距离`。按本批均值，达到0.60相当于把现有归一化秩损失减少约16.92%。这是目标缺口的等价表达，不是能通过删除16.92%样本或纠正固定比例错序就达到的承诺。

当前K_SITE完整冷过程的OLD耗时48.63秒，P_B为26.93秒，约1.81倍；OLD、NEW、A_GROUP三次同条件冷计时的配对比中位数为2.28倍。K_SITE没有精度补偿，不值得替换P_B。新方法成本未知；小标签试点的测量成本也未知，均不以0代替。下一里程碑应是一个至少0.01的稳定净增量且保护条件通过，再讨论是否有证据继续接近0.60。

## 复算方法、范围与证据

读取的270份预测均与冻结训练/测试索引、样本ID、真实标签对齐；三臂当前指标与原表一致。每个测试出现按全测试集秩计算平方误差，将K_SITE相对P_B的变化分配到距离和覆盖层。各层贡献精确加总回−0.018316、−0.011625、−0.009853。样本对纠正、新增、共同错误和互斥分层的加总全部通过。

分层内部Sp每折至少20条才报告，再对有效划分取均值；细层不足20条时保留空值。主图三个OLD距离层均有30个有效划分。OLD/NEW按唯一序列、A_GROUP按A片段作2000次共享聚类重采样，保持一个聚类在不同划分中的共同权重，报告固定原始秩损失贡献的95%描述区间。它不重新拟合，不是加权重排后的Spearman区间，也不承担事后多层的显著性晋级。单个序列可能跨划分进入多个距离层，各层独立序列数不能直接相加。

核心保存记录复算与补充支持分析合计墙钟{wall:.2f}秒、CPU时间{cpu:.2f}秒，在本地完成。此处不包含资料读取、撰写和交付检查时间，也不与历史模型耗时相加。原预测和历史决定保持原路径；本次没有新增模型调用、读取R100标签、生成待测候选、启动远端训练或创建监控。

| 交付 | 路径 |
|---|---|
| 分析口径与完成状态 | {link('分析口径','analysis_contract.json')}，{link('完成汇总','summary.json')} |
| 全部逐样本排序记录 | {link('22,867条测试出现','query_rank_records.csv.gz')} |
| 分层与错序明细 | {link('分层汇总','strata_summary.csv')}，{link('逐划分分层','strata_per_split.csv')}，{link('样本对分层','pair_strata_summary.csv')} |
| 反复错序与覆盖 | {link('OLD反复配对','OLD_repeated_pairs_support.csv.gz')}，{link('支持程度补充结论','support_extension.json')} |
| 位点及家族解释 | {link('各位点相关因子','kernel_site_factors_summary.csv')}，{link('A片段家族贡献','A_family_contributions.csv')} |
| 重现脚本 | [主复算]({(ROOT/'tools/diagnose_ksite_saved_rank_20261110.py').as_posix()})，[支持分析及图]({(ROOT/'tools/extend_ksite_saved_diagnostic_20261110.py').as_posix()}) |

## 解释边界

本次使用已有开发标签定位难点，所有细分结论都是事后诊断。覆盖和错误的关联不是补标签效果的因果估计。数据来源、标签波动、模型先验与真实组合效应都可能影响排序，当前没有重复测量证据可分离它们。原表物理单位仍按既有记录，不自行改写。推荐的局部试点和Jenga备选均处于方案状态，0.60仍是待验证目标。
"""
    REPORT.write_text(text,encoding="utf-8")
    decision = dict(status="COMPLETE_SAVED_PREDICTION_DIAGNOSTIC", source=summary["source_task"],
        retain_baseline="P_B", K_SITE_replacement=False,
        preferred_next_information="local_B_single_and_double_mutant_labels_if_available",
        proposed_label_pilot=dict(training_new=48, prospective_local_holdout=16, existing_anchors=8,
            status="PROPOSED_NOT_EXECUTED", evidence_for_global_060=False),
        fixed_label_fallback=dict(candidate="JengaKernel", controls=["P_B","K_SITE"],
            status="PROPOSED_NOT_EXECUTED", development_outputs=270, cold_repeats=9,
            total_fits=282,total_logical_predicts=294, model_hours_cap=6,active_hours_cap=8),
        new_fit=0,new_predict=0,new_measurement=0,R_labels_read=False,
        infer_label_noise_floor=False, causal_data_gain_identified=False,
        core_analysis_wall_seconds=wall,core_analysis_CPU_seconds=cpu,
        report=REPORT.as_posix())
    (OUT/'stage_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT/'README.md').write_text(f"# K_SITE保存预测分层诊断\n\n状态 COMPLETE_SAVED_PREDICTION_DIAGNOSTIC。\n\n[中文报告]({REPORT.as_posix()})\n\n读取七臂源任务的P_B、K_SITE、K_SHARED三臂270份已有开发预测，新增模型调用与测量均为0。\n\n`strata_summary.csv`区分层内Sp和可相加的总体贡献；`pair_strata_summary.csv`列纠正、新增及共同错序；`stage_decision.json`记录建议及未执行状态。\n",encoding="utf-8")
    print(REPORT.as_posix())


if __name__ == '__main__':
    main()
