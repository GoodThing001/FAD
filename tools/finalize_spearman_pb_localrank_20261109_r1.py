"""Assemble the local Chinese delivery from completed saved experiment records."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
TAG = 'spearman_pb_localrank_20261109_r1'
OUT = ROOT/'reports'/TAG
EVIDENCE = ROOT/'evidence'/TAG
CFG = ROOT/'configs/experiments'/TAG
REPORT = ROOT/'docs/汇报/P_B紧凑B片段关系与训练内秩目标比较报告_20261109.md'
TASKS = ('OLD', 'NEW', 'A_GROUP')
ARMS = ('P_B', 'P_B_B2', 'P_B_RANK')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, digits=3):
    return '未测量（null）' if value is None else f'{float(value):.{digits}f}'


def interval(value):
    return f'[{value["low"]:+.6f}, {value["high"]:+.6f}]'


def link(title, relative):
    return f'[{title}](../../{relative})'


def main():
    complete_path = EVIDENCE/'local_delivery_complete.json'
    if complete_path.exists():
        complete = read(complete_path)
        require(complete.get('status') == 'COMPLETE' and REPORT.is_file(), 'EXISTING_DELIVERY_STATE')
        print(json.dumps(complete, ensure_ascii=False))
        return
    receipt = read(EVIDENCE/'delivery_receipt.json')
    require(receipt['status'] == 'RECOVERED' and not receipt.get('configuration_conflicts'), 'ARCHIVE_NOT_RECOVERED')
    archive = EVIDENCE/'delivery.tar.gz'
    require(archive.is_file() and archive.stat().st_size == receipt['bytes'], 'LOCAL_ARCHIVE_SIZE')
    require((ROOT/'runs'/TAG/'DONE').is_file(), 'RUN_DONE_MISSING')
    execution = read(OUT/'execution_complete.json')
    require(execution['status'] == 'COMPLETE' and execution['models_stopped'], 'MODEL_RUN_NOT_COMPLETE')
    audit = read(OUT/'independent_development_audit.json')
    require(audit['status'] == 'PASS' and audit['completed_outer_units'] == 270
            and audit['contexts_reconstructed'] == 273 and audit['queries_reconstructed'] == 279
            and audit['views_reconstructed'] == 2232 and audit['new_fits'] == 0
            and audit['new_predictions'] == 0 and not audit['R_truth_read'], 'INDEPENDENT_REVIEW_NOT_COMPLETE')
    plan = read(CFG/'frozen_plan.json')
    decision = read(OUT/'development_decision.json')
    require(plan['task'] == TAG and plan['arms'] == list(ARMS)
            and not plan['R_labels_read'] and not plan['confirmation_authorized'], 'TASK_SCOPE')
    require(decision['numerical_complete'] and decision['completed'] == 270
            and decision['status'] == execution['decision'] == audit['scientific_decision'], 'DECISION_IDENTITY')
    require(not decision['confirmation_started'] and not decision['final_model_fit']
            and not decision['deployment'], 'UNEXPECTED_FOLLOWUP')
    metrics = rows(OUT/'development_metrics.csv')
    expected = {(task, str(spec['seed']), arm)
                for task, specs in read(CFG/'splits.json')['development'].items()
                for spec in specs for arm in ARMS}
    actual = {(row['task'], row['seed'], row['arm']) for row in metrics}
    require(len(metrics) == len(actual) == 270 and actual == expected, 'LOCAL_METRIC_MATRIX')
    require(Counter((row['task'], row['arm']) for row in metrics)
            == Counter({(task, arm): 30 for task in TASKS for arm in ARMS}), 'LOCAL_GROUP_COUNTS')
    costs = read(OUT/'cost_summary.json')
    require(costs['call_accounting_status'] == 'PASS' and costs['formal_units'] == 270
            and costs['counted_attempts'] == dict(contexts=273, predictions=279, views=2232), 'LOCAL_COST_COMPLETENESS')
    processes = read(OUT/'process_costs.json')
    require(processes and all(record['exit_code'] == 0 for record in processes), 'CHILD_PROCESS_EXIT')
    model_processes = [record for record in processes if record['name'] != 'CPU_preflight']
    model_wall = sum(record['wall_seconds'] for record in model_processes)
    cpu_preflight_wall = sum(record['wall_seconds'] for record in processes if record['name'] == 'CPU_preflight')
    standalone = rows(OUT/'cost_standalone_units.csv')
    require(len(standalone) == 270 and {(r['task'], r['seed'], r['arm']) for r in standalone} == expected,
            'LOCAL_STANDALONE_COST_MATRIX')
    eligible = [item['candidate'] for item in decision['eligibility'] if item['eligible']]
    require(len(decision['eligibility']) == 2 and {item['candidate'] for item in decision['eligibility']}
            == set(ARMS[1:]), 'CANDIDATE_DECISION_COUNT')
    result_sentence = (f'开发候选 {"、".join(eligible)} 达到冻结收益条件，可作为另行确认的研究对象。'
                       if eligible else '两个新增候选均未达到冻结收益条件，本轮保留 P_B。')
    lines = ['# P_B紧凑B片段关系与训练内秩目标比较', '',
        f'{result_sentence} OLD、NEW、A_GROUP各30个配对划分、三臂共270份正式预测全部完成，独立保存记录复算通过，完整原包已回收。', '',
        f'任务标识：`{TAG}`。完成状态：**DONE**；科学决定：**{decision["status"]}**。', '',
        '## 三臂比较', '',
        '三臂使用相同的D0 2004条与N 900条现有标签来源，同划分的训练和查询索引完全一致。TabPFN-3.5 Base权重、8视图、FP32、原生预处理和模型随机种子20261030保持一致。', '',
        '| 流程 | 输入与训练目标 |', '| --- | --- |',
        '| P_B | 原12个设计位点的ACGU类别，原尺度GBSA目标 |',
        '| P_B_B2 | 保留C12，添加133–134至138–139共六列位置固定的B片段相邻二碱基类别，原尺度GBSA目标 |',
        '| P_B_RANK | 保留C12，目标为当前训练集的百分位平均秩 `(rank−0.5)/n` |', '',
        '所有类别字典和目标统计均仅从当次训练部分建立；两项新增方法分开比较，没有组合或额外选参。', '',
        '| 流程 | OLD平均Sp | NEW平均Sp | A_GROUP平均Sp |',
        '| --- | ---: | ---: | ---: |']
    for arm in ARMS:
        values = [mean(float(row['spearman']) for row in metrics if row['arm'] == arm and row['task'] == task) for task in TASKS]
        lines.append('| '+arm+' | '+' | '.join(f'{value:.6f}' for value in values)+' |')
    lines += ['', 'OLD评价原始D0留出序列，NEW评价新增N留出序列；A_GROUP评价训练中未出现过其A片段的N序列。三项任务的测试来源和组成不同，其绝对Sp之差不能解释为加入数据或改变划分造成的因果效应。方法收益均按各自任务内的同划分P_B配对计算。', '',
        '## 增量收益与门槛', '',
        '| 候选 | 任务 | 平均Sp差 | 中位Sp差 | 配对区间 | 胜/平/负 |',
        '| --- | --- | ---: | ---: | --- | --- |']
    for item in decision['eligibility']:
        for task in TASKS:
            value = item['comparisons'][task]
            confidence = '97.5%' if task == 'OLD' else '95%'
            lines.append(f'| {item["candidate"]} | {task} | {value["mean"]:+.6f} | {value["median"]:+.6f} | {confidence} {interval(value)} | {value["wins"]}/{value["ties"]}/{value["losses"]} |')
    lines += ['', '区间按完整配对划分重采样20000次。OLD两项主要比较使用97.5%区间；NEW与A_GROUP分别使用95%保护区间。', '',
        '| 候选 | OLD均值≥0.005 | OLD区间下界>0 | NEW下界≥−0.01 | A_GROUP下界≥−0.01 | 全部门槛 |',
        '| --- | --- | --- | --- | --- | --- |']
    for item in decision['eligibility']:
        values = ['通过' if item['gates'][key] else '未通过' for key in ('OLD_mean','OLD_interval','NEW','A_GROUP')]
        lines.append('| '+item['candidate']+' | '+' | '.join(values)+' | '+('通过' if item['eligible'] else '未通过')+' |')
    lines += ['', '开发资格要求四项条件同时满足。本轮没有额外的耗时倍数晋级门槛；成本独立呈现。开发通过也只构成继续研究的依据，尚不构成100划分确认或部署结论。', '',
        '## 排序与原尺度误差', '',
        'P_B_RANK的原生输出是百分位目标空间的均值分数。Spearman、top10%召回和best10 regret均按这个分数排序，数值越小代表预测GBSA越小。MAE和RMSE通过训练内唯一百分位秩—GBSA节点的线性逆插值计算，超出训练节点范围时取端点；逆映射只服务原单位误差，不改变主要排序指标的定义。', '',
        '| 任务 | 流程 | top10%召回 | best10 regret | MAE | RMSE |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for task in TASKS:
        for arm in ARMS:
            selected = [row for row in metrics if row['task'] == task and row['arm'] == arm]
            values = [mean(float(row[key]) for row in selected) for key in ('top10_recall','best10_regret','MAE','RMSE')]
            lines.append('| '+task+' | '+arm+' | '+' | '.join(f'{value:.6f}' for value in values)+' |')
    lines += ['', '## 独立复核与回收', '',
        f'独立复核覆盖273份上下文、279份查询和2232个视图，其中正式矩阵为270份预测，合成验收为3份上下文和9次查询。复核精确划分和ID对应、六列相邻组合、训练内类别和目标统计、秩节点及逆插值、CPU/GPU训练状态、八视图与概率分布均值、逐划分指标和配对区间。结果为PASS，新增拟合和预测均为0。', '',
        f'完整归档为{receipt["bytes"]:,}字节，已保存在本地。回收回执记录新增复制{receipt["files_copied"]:,}个文件、已有同内容文件{receipt["identical_existing_files"]:,}个、配置冲突{len(receipt.get("configuration_conflicts", []))}个。原始回收内容和实验日志保留。', '',
        '## 实际成本', '',
        '| 项目 | 实测秒 | 范围 |', '| --- | ---: | --- |',
        f'| 完整控制器墙钟 | {number(execution["driver_wall_seconds"])} | 模型子进程、验收、保存记录复核及报告 |',
        f'| GPU模型子进程累计墙钟 | {number(model_wall)} | 合成、先导及剩余正式矩阵，含进程启动与导入 |',
        f'| 冻结环境CPU验收子进程 | {number(cpu_preflight_wall)} | 表示、目标变换、逆映射与划分验收 |',
        f'| 动作内层累计墙钟 | {number(costs["physical_action_wall_seconds"])} | 上述子进程内部动作 |',
        f'| 动作CPU累计时间 | {number(costs["physical_action_CPU_seconds"])} | CPU计时，不能与墙钟相加 |',
        f'| 保存记录独立复核墙钟 | {number(audit["wall_seconds"])} | 包含于完整控制器墙钟 |',
        f'| 原包回收墙钟 | {number(receipt["wall_seconds"])} | 单列的交付成本 |',
        f'| 失败动作墙钟 | {number(costs["failed_action_wall_seconds"])} | 全部尝试均保留，实际失败成本 |', '',
        '父级、子进程与内部阶段互相包含，不相加作为总成本。上下文账包括权重初始化、输入预处理及上下文建立；动作还包括编码、目标变换、全部预测、证据保存、复核和清理。共享准备与历史任务独立记账。', '',
        '| 任务 | P_B过程秒中位数 | P_B_B2过程秒中位数 | B2/P_B配对比中位数 | P_B_RANK过程秒中位数 | RANK/P_B配对比中位数 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for task in TASKS:
        seconds = {arm: median(float(row['wall_seconds']) for row in standalone if row['task'] == task and row['arm'] == arm) for arm in ARMS}
        ratios = {row['candidate']: row['median_recorded_ratio'] for row in costs['paired_ratios'] if row['task'] == task}
        lines.append(f'| {task} | {seconds["P_B"]:.3f} | {seconds["P_B_B2"]:.3f} | {ratios["P_B_B2"]:.3f} | {seconds["P_B_RANK"]:.3f} | {ratios["P_B_RANK"]:.3f} |')
    counts = costs['counted_attempts']
    peak_gpu = [row['GPU_process_peak_bytes_sampled'] for row in processes if row.get('GPU_process_peak_bytes_sampled') is not None]
    rss = costs.get('peak_tree_RSS_bytes_sampled')
    lines += ['', f'累计尝试为{counts["contexts"]}/273次上下文、{counts["predictions"]}/279次预测和{counts["views"]}/2232个计费视图。实际物理动作共{costs["physical_action_count"]}条。', '',
        f'主机进程树RSS采样峰值为{number(rss/2**30 if rss is not None else None)} GiB；GPU模型进程显存采样峰值为{number(max(peak_gpu)/2**30 if peak_gpu else None)} GiB。资源为采样值，不替代连续峰值测量。', '',
        '表内倍数在本轮同硬件、同执行条件下逐划分计算，再取中位数，不能沿用此前任务的耗时倍数。完整冷端到端部署和各臂进程启动分摊未实测，保持null；本轮无法据此判定完整冷部署成本资格。', '',
        '## 交付证据', '',
        '- '+link('逐划分五项指标',f'reports/{TAG}/development_metrics.csv')+'与'+link('全部配对比较',f'reports/{TAG}/development_paired_results.csv')+'。',
        '- '+link('独立复核',f'reports/{TAG}/independent_development_audit.json')+'与'+link('阶段决定',f'reports/{TAG}/development_decision.json')+'。',
        '- '+link('物理动作账',f'reports/{TAG}/cost_physical_actions.csv')+'、'+link('进程成本',f'reports/{TAG}/cost_processes.csv')+'、'+link('各臂完整过程账',f'reports/{TAG}/cost_standalone_units.csv')+'和'+link('成本范围',f'reports/{TAG}/cost_summary.json')+'。',
        '- '+link('冻结配置',f'configs/experiments/{TAG}/frozen_plan.json')+'、'+link('精确划分',f'configs/experiments/{TAG}/splits.json')+'和'+link('回收回执',f'evidence/{TAG}/delivery_receipt.json')+'。',
        '- '+link('完整归档',f'evidence/{TAG}/delivery.tar.gz')+'与'+link('详细结果报告',f'reports/{TAG}/结果报告.md')+'。', '',
        '## 已知限制', '',
        '30个划分复用同一批现有标签，区间反映划分稳定性，不代表新增外部盲测。秩目标改变了建模尺度，其逆映射误差与原生GBSA均值的误差含义有所区别。本轮没有读取R100真值，也未进行新增测量、条件确认、全量最终拟合或部署。结论限于这两个预先固定的方法。', '']
    text = '\n'.join(lines)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    for target in re.findall(r'\]\(([^)]+)\)', text):
        require((REPORT.parent/target).resolve().is_file(), 'REPORT_LINK_MISSING:'+target)
    if REPORT.exists():
        require(REPORT.read_text(encoding='utf-8') == text, 'EXISTING_REPORT_CONTENT_DIFFERENT')
    else:
        REPORT.write_text(text, encoding='utf-8')
    complete = dict(status='COMPLETE', task=TAG, numerical_complete=True, formal_predictions=270,
        independent_audit='PASS', archive_recovery='RECOVERED', scientific_decision=decision['status'],
        eligible_candidates=eligible, conditional_confirmation=False, new_fits=0, new_predictions=0,
        R_truth_read=False, full_cold_cost='NOT_DETERMINABLE', archive_bytes=receipt['bytes'],
        report=REPORT.relative_to(ROOT).as_posix(), finished_utc=datetime.now(timezone.utc).isoformat(),
        verification='local completion records, full paired result matrix, costs, archive size and report links')
    complete_path.write_text(json.dumps(complete, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(complete, ensure_ascii=False))


if __name__ == '__main__':
    main()
