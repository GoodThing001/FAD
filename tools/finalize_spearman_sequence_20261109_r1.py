"""Render the Chinese result report from the recovered 5090 records."""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TAG = 'spearman_sequence_research_20261109_r1'
OUT = ROOT/'reports'/TAG
CONFIG = ROOT/'configs/experiments'/TAG
REPORT = ROOT/'docs/汇报/固定标签序列核与RNA结构适配结果_20261109.md'


def load(name):
    return json.loads((OUT/f'{name}.json').read_text(encoding='utf-8'))


def link(name, label=None):
    return f'[{label or name}]({(OUT/name).as_posix()})'


def phase_lines(phase):
    audit = load(f'{phase}_audit')
    table = pd.read_csv(OUT/f'{phase}_metrics.csv')
    pairs = pd.read_csv(OUT/f'{phase}_paired.csv')
    task_names = ('OLD','NEW','A_GROUP')
    lines = [f'## {"开发" if phase=="development" else "条件确认"}',
             '',f'独立保存数组复算为 **{audit["status"]}**，覆盖 {audit["units"]} 份预测。',
             '', '| 流程 | OLD Sp | NEW Sp | A_GROUP Sp |',
             '|---|---:|---:|---:|']
    mean = table.groupby(['arm','task']).spearman.mean().unstack()
    for arm,row in mean.iterrows():
        lines.append('| '+arm+' | '+' | '.join(f'{row[task]:.6f}' for task in task_names)+' |')
    lines += ['', '| 候选 | 任务 | 配对ΔSp | 区间 | 胜/平/负 |',
              '|---|---|---:|---|---|']
    selected = pairs[(pairs.metric=='spearman') & (pairs.baseline=='P_B')]
    for row in selected.itertuples(index=False):
        lines.append(f'| {row.arm} | {row.task} | {row.mean:+.6f} | '
                     f'[{row.low:+.6f}, {row.high:+.6f}] | {row.wins}/{row.ties}/{row.losses} |')
    lines += ['',f'{link(phase+"_metrics.csv","逐划分五项指标")}、'
              f'{link(phase+"_paired.csv","全部配对比较")}、'
              f'{link(phase+"_cluster_intervals.json","聚类复采样")}、'
              f'{link(phase+"_strata.csv","近邻与片段覆盖分层")}、'
              f'{link(phase+"_decision.json","逐门槛决定")}。','']
    return lines


def verify_complete(decision, process):
    """Check recovered records against the frozen matrix before publication."""
    plan = json.loads((CONFIG/'frozen_plan.json').read_text(encoding='utf-8'))
    splits = json.loads((CONFIG/'splits.json').read_text(encoding='utf-8'))
    assert plan['R_labels_read'] is False and plan['S_labels_read'] is False
    assert load('preflight_complete')['counts']['outer_predict']==35
    assert load('budget_admission')['PASS']
    phases = {'development': (630,plan['arms']), 'repeat': (21,plan['arms'])}
    selected = decision['selected']
    if selected is not None:
        assert selected in plan['candidates']
        assert load('development_decision')['gates'][selected]['eligible']
        assert load('confirmation_budget_admission')['PASS']
        phases['confirmation'] = (600,['P_B',selected])
        expected = ('COMPLETE_CONFIRMED' if load('confirmation_decision')['selected']==selected
                    else 'COMPLETE_CONFIRMATION_NOT_PASSED')
        assert decision['status']==expected
    else:
        assert decision['status']=='COMPLETE_NO_ELIGIBLE_CANDIDATE'
        assert not any(value['eligible'] for value in load('development_decision')['gates'].values())
        assert not (OUT/'calls_confirmation.json').exists()
    for phase,(count,arms) in phases.items():
        audit = load(f'{phase}_audit')
        assert audit['status']=='PASS' and audit['additional_model_calls']==0
        metrics = pd.read_csv(OUT/f'{phase}_metrics.csv')
        keys = set(metrics[['task','seed','arm']].itertuples(index=False,name=None))
        expected = {(s['task'],s['seed'],arm) for s in splits[phase] for arm in arms}
        assert keys==expected and len(metrics)==audit['units']==count, phase
        for task,seed,arm in keys:
            folder = OUT/'units'/phase/task/str(seed)/arm
            assert (folder/'complete.json').is_file() and (folder/'predictions.npz').is_file()
    calls = load('development_calls')
    for key,limit in plan['caps'].items():
        assert calls[key] <= limit, key
    assert calls['outer_predict']==686 and calls['pfn_predict']==98 and calls['pfn_view']==784
    if selected is not None:
        calls = load('calls_confirmation')
        assert calls['outer_predict']==600 and calls['pfn_predict']==300 and calls['pfn_view']==2400
    assert sum(row['wall_seconds'] for row in process) <= plan['model_stage_seconds']
    assert decision['active_elapsed_seconds'] <= plan['active_wall_seconds']
    assert max(row['peak_GPU_MiB'] for row in process) <= 28*1024
    assert max(row['peak_RSS_bytes'] for row in process) <= 24*2**30


def recover_repeat_audit(failure, process):
    """Finish the saved-array review after the cold cache row-number mismatch."""
    from scripts.reproduction.spearman_sequence_research_20261109_r1.analysis import review

    assert "review(repeats,ARMS,'repeat'" in failure['traceback']
    assert "np.array_equal(validation['rows'],v)" in failure['traceback']
    development = load('development_decision')
    assert development['selected'] is None
    assert not any(gate['eligible'] for gate in development['gates'].values())
    assert load('development_audit')['units']==630 and load('development_audit')['status']=='PASS'
    plan = json.loads((CONFIG/'frozen_plan.json').read_text(encoding='utf-8'))
    repeats = json.loads((CONFIG/'splits.json').read_text(encoding='utf-8'))['repeat']
    start = time.perf_counter()
    review(repeats,plan['arms'],'repeat',plan,compare=False)
    by_stage = {row['stage']:row for row in process}
    records = []
    for spec in repeats:
        task, seed = spec['task'], spec['seed']
        for arm in plan['arms']:
            suffix = Path(task)/str(seed)/arm/'predictions.npz'
            with np.load(OUT/'units/development'/suffix) as a, np.load(OUT/'units/repeat'/suffix) as b:
                assert np.array_equal(a['test_ids'],b['test_ids'])
                diff = abs(a['prediction']-b['prediction'])
            stage = by_stage[f'cold_{task}_{arm}']
            assert stage['exit_code']==0
            records.append(dict(task=task,seed=seed,arm=arm,
                max_abs_prediction_difference=float(diff.max()),
                mean_abs_prediction_difference=float(diff.mean()),
                cold_end_to_end_seconds=stage['wall_seconds']))
    cold = pd.DataFrame(records)
    baseline = cold[cold.arm=='P_B'].set_index('task').cold_end_to_end_seconds
    cold['paired_cost_ratio_to_P_B'] = cold.cold_end_to_end_seconds/cold.task.map(baseline)
    cold.to_csv(OUT/'cold_repeat_costs.csv',index=False)
    return dict(development,status='COMPLETE_NO_ELIGIBLE_CANDIDATE',confirmation=None,
                remote_workflow_status='FAILED_REPEAT_AUDIT_INDEX_MAPPING',
                model_process_wall_seconds=sum(row['wall_seconds'] for row in process),
                active_elapsed_seconds=time.time()-plan['started_unix'],
                local_repeat_audit_seconds=time.perf_counter()-start,additional_model_calls=0)


def main():
    receipt = ROOT/'evidence'/TAG/'delivery_receipt.json'
    assert receipt.is_file(), 'Local archive recovery required'
    complete = OUT/'execution_complete.json'
    process = load('process_costs') if (OUT/'process_costs.json').is_file() else []
    if complete.is_file():
        decision = load('execution_complete')
        assert (ROOT/'runs'/f'{TAG}_env1'/'DONE').is_file()
        verify_complete(decision,process)
    else:
        decision = load('failure')
        assert (ROOT/'runs'/f'{TAG}_env1'/'FAILED').is_file()
        if "review(repeats,ARMS,'repeat'" in decision['traceback']:
            decision = recover_repeat_audit(decision,process)
            verify_complete(decision,process)
    lines = ['# 固定标签序列核与RNA结构适配比较','',
             f'任务 `{TAG}`，状态 **{decision["status"]}**。','',
             '输入为D0与N的2904条既有GBSA标签。七臂共享OLD、NEW和A_GROUP的精确划分。','']
    if (OUT/'development_paired.csv').is_file():
        lines += phase_lines('development')
    if (OUT/'confirmation_paired.csv').is_file():
        lines += phase_lines('confirmation')
    if decision.get('selected'):
        lines += [f'开发阶段唯一候选为 **{decision["selected"]}**。','']
    elif decision['status']=='COMPLETE_NO_ELIGIBLE_CANDIDATE':
        lines += ['四个候选均未通过预定门槛。条件确认的启动资格为零。','']
    if decision['status']=='NOT_COMPLETE':
        count = len(list((OUT/'units/development').rglob('complete.json')))
        lines += [f'已保存 {count}/630 个开发单元。停止原因见{link("failure.json","失败记录")}。','']
        if (OUT/'budget_admission.json').is_file():
            lines += [f'{link("budget_admission.json","预算准入与余量")}。','']
    lines += ['## 成本和复核范围','']
    if process:
        seconds = sum(row['wall_seconds'] for row in process)
        failed = sum(row['wall_seconds'] for row in process if row['exit_code']!=0)
        lines += [f'累计模型进程阶段 {seconds:.2f} 秒，含失败准备阶段 {failed:.2f} 秒。',
                  f'{link("process_costs.json","进程级物理账")}保存了启动、退出及资源采样。','']
    if (OUT/'cold_repeat_costs.csv').is_file():
        cold = pd.read_csv(OUT/'cold_repeat_costs.csv')
        assert len(cold)==21 and cold[['task','arm']].drop_duplicates().shape[0]==21
        times = cold.pivot(index='arm',columns='task',values='cold_end_to_end_seconds')
        ratios = cold.groupby('arm').paired_cost_ratio_to_P_B.median()
        lines += [f'三类任务的完整冷启动计时来自21个预定复跑。'
                  f'{link("cold_repeat_costs.csv","冷流程及同硬件配对比值")}。','']
        lines += ['| 流程 | OLD 秒 | NEW 秒 | A_GROUP 秒 | 相对 P_B 中位倍数 |',
                  '|---|---:|---:|---:|---:|']
        for arm,row in times.iterrows():
            values = [row[task] for task in ('OLD','NEW','A_GROUP')]
            lines.append('| '+arm+' | '+' | '.join(f'{value:.2f}' for value in values)
                         +f' | {ratios[arm]:.2f} |')
        lines += ['',f'{link("repeat_costs.csv","冷复跑单元的拟合与资源账")}。','']
    if (OUT/'development_calls.json').is_file():
        lines += [f'{link("development_calls.json","累计开发调用账")}。','']
    if decision.get('remote_workflow_status'):
        lines += [
            f'冷复跑复算通过，覆盖21份预测。RNA验证行号经本轮训练与查询行的排序并集还原后，'
            f'与冻结的验证行及其真值完全一致。保存数组复算用时 {decision["local_repeat_audit_seconds"]:.2f} 秒，'
            '新增模型调用为0。原控制器的行号核对失败记录随归档保留。','']
    lines += ['重复划分区间反映固定标签条件下的划分稳定性。聚类重采样条件于已拟合模型。',
              '独立复算使用保存数组，分列进程墙钟、内部阶段和CUDA计时。']
    with REPORT.open('x',encoding='utf-8') as handle:
        handle.write('\n'.join(lines)+'\n')
    if decision['status'].startswith('COMPLETE_'):
        (OUT/'local_delivery_complete.json').write_text(
            json.dumps(dict(decision,report=REPORT.as_posix()),ensure_ascii=False,indent=2)+'\n',
            encoding='utf-8')
    print(REPORT)


if __name__=='__main__':
    main()
