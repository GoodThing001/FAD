"""Summarize the saved round-14 records without model execution."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = 'p12_ranking_round14_20261026_execution'
REPORT = ROOT / 'reports' / TAG
SNAPSHOT = ROOT / 'evidence' / TAG / 'remote_snapshot_20261026'
RAW = SNAPSHOT / 'reports' / TAG
OUT = REPORT / 'delivery_20261026'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def table(frame):
    def cell(value):
        if pd.isna(value):
            return '—'
        if isinstance(value, (float, np.floating)):
            return f'{value:.6f}'
        return str(value)
    return '\n'.join([
        '| ' + ' | '.join(frame.columns) + ' |',
        '|' + '|'.join(['---'] * len(frame.columns)) + '|',
        *['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)]
    ])


def main():
    metrics = pd.read_csv(RAW / 'development_metrics.csv', float_precision='round_trip')
    paired = read(RAW / 'paired_results.json')
    decision = read(RAW / 'stage_decision.json')
    audit = read(RAW / 'independent_audit.json')
    terminal = read(RAW / 'BATCH_COMPLETE.json')
    ledger = read(RAW / 'call_ledger.json')
    resource = read(RAW / 'complete_cost_summary.json')
    plan = read(ROOT / 'configs' / 'experiments' / TAG / 'frozen_plan.json')
    assert (SNAPSHOT / 'runs' / TAG / 'DONE').exists()
    assert audit['status'] == 'PASS_COMPLETE_DEVELOPMENT_AUDIT'
    assert len(metrics) == 420 and not metrics.duplicated(['seed', 'flow']).any()
    assert metrics.groupby(['phase', 'flow']).size().eq(30).all()
    assert len(list((RAW / 'cells').glob('*.csv'))) == 420
    assert len(list((RAW / 'splits').glob('*.json'))) == 60
    assert len(list((RAW / 'fit_states').rglob('fitted_state.pt'))) == 1716
    assert ledger['attempts'] == ledger['completed'] == terminal['ledger']['attempts']
    assert decision['status'] == 'COMPLETE_NO_PROMOTION' and not decision['confirmation_started']
    assert terminal['elapsed_seconds'] <= 64800 and ledger['GPU_stage_wall_seconds'] <= 57600
    assert not (RAW / 'FAILED.json').exists()
    resamples = np.random.default_rng(plan['comparisons']['bootstrap_rng']).integers(0, 30, (20000, 30))
    for comparison in paired['comparisons']:
        subset = metrics[metrics.phase.eq(comparison['phase'])]
        candidate = subset[subset.flow.eq('R')].sort_values('seed')
        base = subset[subset.flow.eq(comparison['comparison'].split('-')[1])].sort_values('seed')
        assert np.array_equal(candidate.seed, base.seed)
        delta = candidate[comparison['metric']].to_numpy() - base[comparison['metric']].to_numpy()
        interval = np.quantile(delta[resamples].mean(axis=1), [.0125, .9875])
        assert np.allclose([delta.mean(), *interval], [comparison['mean'], comparison['ci_low'], comparison['ci_high']], atol=1e-12, rtol=1e-12)

    summary = metrics.groupby(['phase', 'flow']).agg(
        seeds=('seed', 'count'), spearman=('spearman', 'mean'), top10_recall=('top10_recall', 'mean'),
        best10_regret=('best10_regret', 'mean'), mae=('mae', 'mean'), rmse=('rmse', 'mean')).reset_index()
    distance = pd.read_csv(RAW / 'distance_metrics.csv', float_precision='round_trip')
    valid = distance[distance.status.eq('COMPLETE')]
    dist_summary = valid.groupby(['phase', 'flow', 'distance']).agg(
        valid_seeds=('seed', 'count'), mean_rows=('n', 'mean'), spearman=('spearman', 'mean'),
        top10_recall=('top10_recall', 'mean'), best10_regret=('best10_regret', 'mean')).reset_index()
    selections = pd.read_csv(RAW / 'selection_summary.csv')
    selected = selections.groupby(['phase', 'flow', 'selected_grid_index']).size().reset_index(name='seeds')
    cold = pd.read_csv(RAW / 'cold_costs_by_seed.csv', float_precision='round_trip')
    assert np.isclose(cold.R_over_T.median(), decision['costs']['median_seedwise_R_over_T'])
    cost_summary = cold.groupby('phase').agg(
        R_cold_median=('R_complete_cold_seconds', 'median'), M_cold_median=('M_complete_cold_seconds', 'median'),
        T_cold_median=('T_complete_cold_seconds', 'median'), ratio_median=('R_over_T', 'median')).reset_index()
    components = []
    for path in (RAW / 'fit_states' / 'main').rglob('result.json'):
        row = read(path)
        components.append({'flow': row['objective'], 'fit_part': 'final' if path.parent.name == 'final' else 'inner',
            **{key: row[key] for key in ['preprocessing_seconds', 'construction_transfer_seconds', 'training_seconds',
                'training_CPU_seconds', 'training_CUDA_ms', 'R_pair_seconds', 'state_save_seconds',
                'prediction_seconds', 'complete_cell_seconds', 'valid_pair_presentations', 'distinct_pairs', 'zero_pair_steps', 'clipped_steps']}})
    component_summary = pd.DataFrame(components).groupby(['flow', 'fit_part']).median().reset_index()
    tree_costs = []
    for path in (RAW / 'resources').glob('*_tree_components.json'):
        for arm, values in read(path).items():
            tree_costs.append({'flow': arm, **values})
    tree_summary = pd.DataFrame(tree_costs).groupby('flow').median().reset_index()
    OUT.mkdir(exist_ok=False)
    for name, frame in [('metric_summary.csv', summary), ('distance_summary.csv', dist_summary),
                        ('selection_frequency.csv', selected), ('cold_cost_summary.csv', cost_summary),
                        ('MLP_component_cost_summary.csv', component_summary), ('tree_component_cost_summary.csv', tree_summary)]:
        frame.to_csv(OUT / name, index=False, float_format='%.17g')
    write(OUT / 'delivery_review.json', {
        'status': 'PASS_SAVED_RESULT_DELIVERY_REVIEW', 'scope': 'collection completeness, saved aggregates and paired bootstrap only',
        'scientific_audit_reused': audit['status'], 'formal_predictions': 420, 'fit_states_collected': 1716,
        'new_model_calls': 0, 'paired_intervals_recomputed': len(paired['comparisons']),
        'complete_local_snapshot': str(SNAPSHOT.relative_to(ROOT)),
        'terminal_status_source': 'call_ledger.json and BATCH_COMPLETE.json; development_progress.json is the last completed split',
        'stage_decision': decision['status']})

    def link(name, label):
        return f'[{label}](../../reports/{TAG}/{name})'
    moment = datetime.fromtimestamp(terminal['completed_unix'], timezone(timedelta(hours=8)))
    main_pairs = pd.DataFrame([p for p in paired['comparisons'] if p['primary_corrected_family']])
    pair_table = main_pairs[['comparison', 'mean', 'ci_low', 'ci_high', 'wins', 'ties', 'losses']]
    gate_rows = pd.DataFrame([{'gate': key, 'passed': value} for key, value in decision['gates'].items()])
    name = '\u7b2c\u5341\u56db\u8f6eP12\u6392\u5e8f\u76ee\u6807\u9002\u914d\u5b9e\u9a8c\u62a5\u544a_20261026.md'
    target = ROOT / 'docs' / '\u6c47\u62a5' / name
    if target.exists():
        target = target.with_name(target.stem + '_\u4ea4\u4ed81.md')
    lines = [
        '# 第十四轮P12排序目标适配实验报告', '',
        '状态：**COMPLETE_NO_PROMOTION**。30个随机和30个第一片段分组划分、420份外层预测及预定独立复核全部完成。', '',
        '成对排序R相对匹配平方误差M的随机Spearman提高0.014146，97.5%校正配对区间[0.009257, 0.019063]，26/0/4胜平负。相对固定TabICLv2＋P12强对照T，R降低0.054822，区间[−0.064092, −0.046231]，0/0/30胜平负。排序目标适配对本轮固定容量MLP有效，但没有形成超越强对照的整体流程。', '',
        'R的随机平均Spearman为0.455765，T为0.510586。R的随机顶部召回和best10 regret、分组排序与顶部召回均未满足相对T的冻结约束；成本和完整性门槛通过。本轮结束，不启动100种子确认。保留固定XGB＋P12与原三成员等权秩融合，TabICL继续作为未完成100种子确认的研究强对照。', '',
        '结果依据：' + link('stage_decision.json', '机读阶段决定') + '、' + link('paired_results.json', '配对结果') + '。', '',
        '## 冻结方法与评价', '',
        '唯一数据为fad_latest_20261021：2004条149nt序列、独立gbsa最小化。12个位点115–119、133–139按ACGU编码为48列P12；输入标准化只拟合当前训练部分。随机种子151001–151030，训练/测试1603/401；分组种子153001–153030，第一片段整组划分。所有流程共享精确外层索引。', '',
        'M/R共用48→128→64→1、GELU、第一隐层后Dropout(0.1)，共14593参数；FP32、关闭AMP/TF32。AdamW、梯度范数裁剪5、batch128，每拟合恰好1200次更新，无早停。M/R及各参数设置共享初始化、小批日程和Dropout随机流。M使用当前训练部分目标均值/标准差，预测恢复原始尺度；R不作能量单位解释。', '',
        '四设置固定为C0=(lr0.001, wd0.01)、C1=(0.0003, 0.01)、C2=(0.001, 0.0001)、C3=(0.0003, 0.0001)。每目标各做4×3内折，以平均内层Spearman最大者选择，1e−12内同分按固定索引优先，再在完整外层训练集重训。分组任务内折仍按第一片段分组；不剔除失败设置。', '',
        '每步对128条原序列各计算一次标量分数，再构造无序对。对原始float64标签精确不同的i、j，损失为softplus[−sign(y_j−y_i)(s_j−s_i)]的均值，温度1，低分优先。同值对排除；样本对不是新增独立标签。', '',
        '```mermaid', 'flowchart LR',
        '    accTitle: Matched training objective comparison',
        '    accDescr: Each shared outer split selects four optimizer settings using three training-only inner folds, then refits and evaluates once on the held-out set.',
        '    outer_split["共享外层训练集"] --> inner_select["M/R各自四设置×三内折"]',
        '    inner_select --> refit_model["各自冻结选择并完整重训"]',
        '    refit_model --> outer_test["共同外层测试及T强对照"]', '```', '',
        '固定参照为XGB＋P12、CatBoost＋PE、RF＋PKE，以及这三个成员的等权秩融合F_EQ。TabICL源码、公开权重、八视图及训练内预处理沿用冻结配置。流程与参数见[正式冻结配置](../../configs/experiments/' + TAG + '/frozen_plan.json)。', '',
        '## 排序、顶部发现与能量误差', '', table(summary), '',
        '表为逐种子算术均值。Spearman使用未舍入预测的rankdata＋pearsonr。top10%数量按当前测试样本量向上取整；best10 regret为预测最优十条中的最低真实gbsa减完整测试集最低gbsa，越低越好；顶部并列按十二位小数后canonical_index处理。R与F_EQ为排序分数，MAE/RMSE不适用，缺失不填0。', '',
        link('delivery_20261026/metric_summary.csv', '完整指标汇总') + '；' + link('development_metrics.csv', '逐种子指标') + '。', '',
        '## 两项校正配对比较', '', table(pair_table), '',
        '两个随机Spearman主比较统一Bonferroni校正，各用双侧97.5% percentile-bootstrap区间，20000次共同重采样，随机源2026102614；每次以种子配对差为单位，未把重复出现的测试样本当作独立标签。', '',
        'R−T检验整体流程能否超过强对照，结果为负。R−M支持固定容量网络上的目标适配流程收益；由于各目标独立执行训练内选参，归因口径为完整适配流程，不将差异全部归因于损失公式。M只是匹配对照，不晋级。实际随机M/R均选择C1；分组M全部选C1，R有29种子选C1、1种子选C3。', '',
        '相对T，随机top10%召回差−0.043089，best10 regret增加2.193682；分组Spearman差−0.053059，顶部召回差−0.056464，best10 regret增加0.646871。相对M，R虽改善排序，但随机best10 regret增加1.000954，其97.5%描述性区间[−0.105337, 2.313020]跨零，不能据此认定顶部发现改善。次要区间不替代随机主比较。', '',
        link('paired_results.json', '所有比较、区间及胜平负') + '；' + link('delivery_20261026/selection_frequency.csv', '选参频数') + '。', '',
        '## 片段外推与训练距离', '',
        '第一片段整组任务中，R平均Spearman0.388380、M为0.375858、T为0.441440、原融合为0.442617；分组指标属于外推诊断，不替代随机主终点。', '',
        table(dist_summary[dist_summary.flow.isin(['R', 'M', 'T'])]), '',
        '距离为12位点到当前训练集的最近Hamming距离，每层至少20条才计算该层指标。随机距离1/2/≥3的R均低于T，差距未仅集中于最远层；分组距离2与≥3同样如此。距离层标签分布与样本量不同，这些均值不能单独解释因果或作为事后选模型依据。', '',
        link('delivery_20261026/distance_summary.csv', '全部流程距离汇总') + '；' + link('distance_metrics.csv', '逐划分分层及缺失状态') + '。', '',
        '## 完整成本与调用预算', '', table(cost_summary), '',
        f"60个逐种子R完整冷流程/T完整冷流程比值的中位数为{decision['costs']['median_seedwise_R_over_T']:.6f}，低于50。各部署流程独立计入完整启动、公用P12处理、各自完整内层搜索/重训和预测，不把费用除以60。三个预定计时种子的R单条与401条完整端到端最大值为{decision['costs']['R_single_e2e_max_seconds']:.6f}秒和{decision['costs']['R_query401_e2e_max_seconds']:.6f}秒，均低于60秒；端到端包含启动、状态恢复、P12和输出。", '',
        f"本批于北京时间{moment:%Y-%m-%d %H:%M:%S}完成。原批起点至完成{terminal['elapsed_seconds']/3600:.3f}小时，GPU模型阶段累计{ledger['GPU_stage_wall_seconds']/3600:.3f}小时，分别低于18/16小时。子进程全生命周期CPU累计{resource['full_child_CPU_seconds']:.3f}秒，driver另计{resource['driver_CPU_including_startup_seconds']:.3f}秒；CPU由OS wait4覆盖解释器启动与导入。NVML按PID采样的完整GPU进程峰值{resource['full_GPU_process_peak_GiB']:.3f}GiB，主机进程树RSS峰值{resource['host_process_tree_peak_RSS_GiB']:.3f}GiB，低于8/16GiB上限。", '',
        '| 调用项目 | 实际完成 | 冻结上限 |', '|---|---:|---:|',
        '| MLP拟合 | 1716 | 1716 |', '| MLP预测 | 1728 | 1728 |',
        '| 训练网络前向 | 2059200 | 2059200 |', '| 原序列训练曝光 | 263577600 | 263577600 |',
        '| TabICL上下文 | 66 | 66 |', '| TabICL预测/逻辑视图 | 72/576 | 72/576 |',
        '| 固定树成员拟合/预测 | 180/378 | 180/378 |', '',
        '1716拟合包括60外层×两目标×13拟合=1560，以及6个预定完整重复×两目标×13=156。新增合成模型调用为0。每拟合1200次前向、153600次序列曝光，R每步最多8128个无序对；有效呈现数、不同对数与零对步数逐状态保留。', '',
        '组件成本的分位数彼此不相加充当总成本分位数，公用冷启动收费与物理进程时间也不重复求和。纯驻留预测单列，不能替代完整端到端门槛。NVML20ms目标采样给出采样峰值，各动作保留实际最大采样间隙；历史合成测量缺失值仍保留。', '',
        link('delivery_20261026/MLP_component_cost_summary.csv', '预处理/构造/训练/成对/保存/预测组件成本') + '；' + link('delivery_20261026/tree_component_cost_summary.csv', '树参照组件成本') + '；' + link('cold_costs_by_seed.csv', '逐种子完整冷成本') + '；' + link('endpoint_timings.json', '三种子端到端及驻留计时') + '；' + link('complete_cost_summary.json', '完整资源账') + '。', '',
        '## 独立审计与阶段决定', '',
        '独立审计状态PASS_COMPLETE_DEVELOPMENT_AUDIT：420份外层预测、1716个完整拟合状态、精确外层/内折、原始真值、初始化/小批/Dropout随机流、1200步更新、成对计数与选参完整性均已验收，完成31215项检查。六种子完整独立重复的MLP预测最大差为0；树状态复放、TabICL八视图及训练统计复核均在原调用预算内完成。终端审计新增模型调用为0。', '',
        table(gate_rows), '',
        '整体流程门槛与0.60入口均未通过，不具备确认资格。保留本轮排序适配相对匹配M的正证据，但不采用该MLP替代T或现有主线，不追加本轮搜索。下一阶段若继续研究排序目标，需要另行冻结方案；当前结果只约束这套P12、容量、优化器格与训练预算。', '',
        link('independent_audit.json', '服务器独立审计') + '；' + link('delivery_20261026/delivery_review.json', '本地回收与汇总复核') + '；' + link('call_ledger.json', '最终调用账') + '；' + link('BATCH_COMPLETE.json', '完整批次终态') + '。', '',
        '## 证据位置与局限', '',
        '- [完整本地运行、状态、源码及配置快照](../../evidence/' + TAG + '/remote_snapshot_20261026/)。',
        '- [420份逐预测与逐单元指标](../../evidence/' + TAG + '/remote_snapshot_20261026/reports/' + TAG + '/cells/)。',
        '- [60份共享外层及训练内划分](../../evidence/' + TAG + '/remote_snapshot_20261026/reports/' + TAG + '/splits/)。',
        '- [全部1716拟合状态及选参记录](../../evidence/' + TAG + '/remote_snapshot_20261026/reports/' + TAG + '/fit_states/)。',
        '- [原始执行报告](../../evidence/' + TAG + '/docs/汇报/第十四轮P12排序目标适配实验报告_20261026.md)。', '',
        '本批是当前同一张2004条表的重复划分评价，不是独立外部验证。没有标签重复性证据，不能估计真实噪声上限或断言0.60不可达；高误差不作为删除或修正标签的依据。排序改善没有自动转化为顶部发现改善。第十二轮CLOSED_FAILED_IMPLEMENTATION与第十三轮COMPLETE_NO_PROMOTION保持不变。', ''
    ]
    with target.open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    write(OUT / 'report_location.json', {'path': str(target.relative_to(ROOT))})
    print(json.dumps({'status': 'COMPLETE', 'report': str(target), 'review': str(OUT / 'delivery_review.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
