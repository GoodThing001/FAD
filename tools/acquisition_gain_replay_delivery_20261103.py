"""Local recovery identity checks and predictive-gain comparison report."""
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.stats import rankdata, pearsonr

ROOT = Path(__file__).resolve().parents[1]
TAG = 'acquisition_gain_replay_20261103'
EVIDENCE = ROOT/'evidence'/TAG
RECOVERED = EVIDENCE/'recovered'
OUT = ROOT/'reports'/TAG


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    cpu, wall = time.process_time(), time.time()
    source = RECOVERED/'reports'/TAG
    assert read(RECOVERED/'runs'/TAG/'DONE')['acceptance_ok']
    assert read(source/'independent_audit.json')['status'] == 'PASS_INDEPENDENT_OFFLINE_REPLAY_AUDIT'
    inventory = read(EVIDENCE/'inventory.json')
    assert all((RECOVERED/r['path']).stat().st_size == r['bytes'] for r in inventory['files'])
    for path in source.rglob('*'):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        destination = OUT/relative
        if destination.exists():
            if relative.as_posix() == 'CPU_RULE_TESTS_PASS.json':
                destination = OUT/'remote_CPU_RULE_TESTS_PASS.json'
                assert not destination.exists()
            else:
                assert destination.read_bytes() == path.read_bytes(), str(relative)
                continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    for name in [TAG, TAG+'_CPU_remote']:
        assert not (ROOT/'runs'/name).exists()
        shutil.copytree(RECOVERED/'runs'/name, ROOT/'runs'/name)
    protected = OUT/'preserved_inputs'
    for relative, stored in read(protected/'files.json').items():
        assert (ROOT/relative).read_bytes() == (protected/stored).read_bytes(), relative
    plan = read(ROOT/'configs/experiments'/TAG/'frozen_plan.json')
    specs = read(ROOT/'configs/experiments'/TAG/'shared_splits.json')
    decision = read(OUT/'decision.json')
    with (OUT/'metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
        metrics = list(csv.DictReader(handle))
    assert len(metrics) == 800
    lookup = {(r['phase'], int(r['seed']), r['method']): r for r in metrics}
    allocations, availability = [], Counter()
    differences = {'group': [], 'random': []}
    for spec in specs:
        folder = OUT/spec['phase']/str(spec['seed'])
        for method in ['initial', 'v2_R', 'VNS', 'greedy']:
            path = folder/'initial_evaluation.npz' if method == 'initial' else folder/method/'evaluation.npz'
            with np.load(path) as saved:
                actual = float(pearsonr(rankdata(saved['truth']), rankdata(saved['prediction'])).statistic)
                assert abs(actual-float(lookup[spec['phase'], spec['seed'], method]['spearman'])) < 1e-12
                residual = saved['truth']-saved['prediction']
                for name, value in [('mae', np.mean(abs(residual))), ('rmse', np.sqrt(np.mean(residual**2)))]:
                    assert abs(float(value)-float(lookup[spec['phase'], spec['seed'], method][name])) < 1e-12
        differences[spec['phase']].append(float(lookup[spec['phase'], spec['seed'], 'VNS']['spearman'])-float(lookup[spec['phase'], spec['seed'], 'v2_R']['spearman']))
        selection = read(folder/'selection.json')
        allocations.append([len(selection[k]) for k in ['M', 'S', 'C']])
        availability.update(selection['mechanism_available'])
    independent_intervals = {}
    for phase, seed in [('group', 2026110301), ('random', 2026110302)]:
        values = np.array(differences[phase])
        draws = np.random.default_rng(seed).integers(0, len(values), (10000, len(values)))
        CI = np.quantile(values[draws].mean(1), [.025, .975])
        reported = decision['phases'][phase]['VNS_minus_v2_R_spearman']
        assert np.allclose(CI, reported['CI95'], atol=1e-12, rtol=0) and abs(values.mean()-reported['mean']) < 1e-12
        independent_intervals[phase] = {'mean': float(values.mean()), 'CI95': CI.tolist()}
    comparisons = {}
    for phase in ['group', 'random']:
        seeds = [s['seed'] for s in specs if s['phase'] == phase]
        comparisons[phase] = {}
        for reference in ['v2_R', 'greedy']:
            for metric in ['spearman', 'mae', 'rmse']:
                name = f'VNS_minus_{reference}_{metric}'
                signed = np.array([float(lookup[phase, seed, 'VNS'][metric])-float(lookup[phase, seed, reference][metric]) for seed in seeds])
                improvement = signed if metric == 'spearman' else -signed
                comparisons[phase][name] = {'mean_signed_difference': float(signed.mean()),
                    'CI95_signed_difference': decision['phases'][phase][name]['CI95'],
                    'better': int((improvement > 0).sum()), 'ties': int((improvement == 0).sum()),
                    'worse': int((improvement < 0).sum()), 'better_direction': 'higher' if metric == 'spearman' else 'lower'}
    write(OUT/'directional_comparisons.json', comparisons)
    costs = read(OUT/'process_costs.json')
    counts = costs['ledger']
    assert counts['model_loads_attempted'] == 1 and counts['contexts_attempted'] == counts['contexts_completed'] == 800
    assert counts['predicts_attempted'] == counts['predicts_completed'] == plan['limits']['predicts_attempted']
    assert counts['views_charged'] == counts['views_completed'] == 8*counts['predicts_attempted']
    allocation = {'mean': np.mean(allocations, axis=0).tolist(), 'minimum': np.min(allocations, axis=0).tolist(),
                  'maximum': np.max(allocations, axis=0).tolist(), 'columns': ['M', 'S', 'C'], 'relation_availability_total': dict(availability)}
    recommendation = decision['recommendation']
    csv_name = 'pending_candidates_1000_vns_ils_20261102.csv' if decision['VNS_passed_registered_gate'] else 'pending_candidates_1000_predict_gain_v2_20261031.csv'
    chosen_csv = ROOT/'data/latest_20261021'/csv_name
    receipt = {'status': 'COMPLETE_AUDITED_OFFLINE_PREDICTIVE_REPLAY', 'recommendation': recommendation,
               'suggested_existing_csv': str(chosen_csv), 'preserved_candidate_lists': True, 'automatic_replacement': False,
               'paired_intervals_recomputed_locally': independent_intervals, 'allocation': allocation,
               'metrics_recomputed_locally': ['spearman', 'mae', 'rmse'],
               'difference_count_semantics': 'Raw decision wins/losses count positive/negative differences; directional_comparisons.json uses metric-specific better/worse. Spearman gate is unchanged.',
               'local_CPU_seconds': time.process_time()-cpu, 'local_wall_seconds': time.time()-wall,
               'model_calls_added_by_delivery': 0, 'real_labels_received': 0, 'measurement_submissions': 0, 'R_reveals': 0,
               'real_batch_state': 'PENDING_PROTOCOL/PARKED', 'whole_task_CPU_seconds': None, 'monetary_cost': None}
    write(OUT/'delivery_receipt.json', receipt)
    lines = ['# v2与VNS/ILS预测增益离线回放结果', '',
             '活动数据fad_latest_20261021，2004条149nt。200组新注册配对划分全部完成，独立CPU审计通过。现有两份1000条名单均保留，测量提交、真实新标签接收和R揭示均为0。', '',
             '## 同预算比较', '',
             '每组初始400条标签，每种策略一次新增900条历史标签，更新上下文共1300条。在相同H上评价；100组A片段背景隔离、100组随机划分。v2为已交付的均匀随机规则，VNS为严格限制只能在U索取真值的有限池适配规则，预测贪心为对照。', '',
             '同预算指相同的新增真实标签数量；三种策略的选样计算量并不相等。评价器均固定为TabICLv2、48列P12、FP32、8视图原生均值，只更新上下文，不微调模型权重。', '',
             '|测试划分|初始Spearman|v2更新后|VNS更新后|贪心更新后|VNS−v2|配对95%区间|', '|---|---:|---:|---:|---:|---:|---|']
    for phase, label in [('group', 'A背景隔离'), ('random', '随机')]:
        part = decision['phases'][phase]
        means = part['means']
        delta = part['VNS_minus_v2_R_spearman']
        lines.append(f"|{label}|{means['initial']['spearman']:.6f}|{means['v2_R']['spearman']:.6f}|{means['VNS']['spearman']:.6f}|{means['greedy']['spearman']:.6f}|{delta['mean']:+.6f}|[{delta['CI95'][0]:+.6f}, {delta['CI95'][1]:+.6f}]|")
    lines += ['', '## 学习增量与误差', '',
              '学习增量为更新后H集Spearman减同组初始H集Spearman；选样增益为VNS学习增量减v2学习增量，等于两种更新模型的H集Spearman之差。Spearman差没有MMGBSA单位，不是百分比，也不是此前搜索最小预测值的0.0671。', '',
              '|划分|方法|Spearman学习增量|MAE|RMSE|', '|---|---|---:|---:|---:|']
    for phase, label in [('group', 'A背景隔离'), ('random', '随机')]:
        for method in ['v2_R', 'VNS', 'greedy']:
            m = decision['phases'][phase]['means'][method]
            lines.append(f"|{label}|{method}|{m['learning_increment']:+.6f}|{m['mae']:.6f}|{m['rmse']:.6f}|")
    lines += ['', 'MAE和RMSE越低越好。各指标优劣次数见directional_comparisons.json；原始decision.json的wins/losses仅按差值正负计数，不能直接解释为误差指标的胜负。Spearman晋级判断不受此字段口径影响。配对Spearman区间以完整划分为重抽样单位，10000次bootstrap。历史样本在划分之间重复使用，区间反映固定数据集上的划分随机性，不能当作100个独立RNA实验的总体推断。', '',
              '## 有限池可用性', '',
              f"回放中M/S/C平均数量为{allocation['mean'][0]:.2f}/{allocation['mean'][1]:.2f}/{allocation['mean'][2]:.2f}，最小值{allocation['minimum']}，最大值{allocation['maximum']}。关系可用性合计：{dict(availability)}。", '',
              '历史2004条中没有完整36单点邻域。U之外的机制关系没有真值，按冻结适配规则记录UNLABELABLE，并将节余额度补覆盖；没有用预测标签补齐。因此该比较主要检验有限池中的搜索推荐与覆盖，不能直接验证原1000条中396条机制候选的实际预测收益。', '',
              '## 建议与范围', '',
              ('VNS有限池适配规则通过注册的Spearman晋级门槛，可作为后续选样依据；真实新空间以及完整机制块的收益仍待验证。' if decision['VNS_passed_registered_gate'] else 'VNS有限池适配规则没有通过注册的Spearman晋级门槛。以提高代理预测能力为目标，建议保留v2均匀随机名单作为实际测量优先版本。'), '',
              f'建议对应的现有文件：`data/latest_20261021/{csv_name}`。两份CSV均未改写或自动提交。', '',
              '本回放为400→1300条上下文；实际新增900条有效训练标签后是2004→2904条，不能据此承诺精确的实际Spearman提升。隔离R100仍是未来检验真实新增数据收益的独立外测。候选批次继续PENDING_PROTOCOL/PARKED。', '',
              '## 成本与证据', '',
              f"模型加载{counts['model_loads_attempted']}次，训练上下文{counts['contexts_attempted']}次，预测尝试{counts['predicts_attempted']}次，计费视图{counts['views_charged']}个；模型预测失败{counts['predicts_attempted']-counts['predicts_completed']}次。实验进程墙钟{costs['wall_seconds']:.3f}秒，CPU{costs['CPU_seconds']:.3f}秒，包含选择、推理和独立审计，嵌套分项不重复累加。货币费用与未完整计量的整项CPU为null。", '',
              '原始指标metrics.csv；注册规则及划分位于同名configs目录；每组保存初始上下文、committed_batches.json、oracle_reveal.json、selection.json、搜索查询/事件及H预测。独立审计independent_audit.json，本地接收与区间复算delivery_receipt.json，调用账call_ledger.json，成本process_costs.json。']
    (OUT/'回放结果与测量建议.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
