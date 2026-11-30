"""Prepare review materials from the completed, independently audited delivery."""
import csv
import json
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
TAG = 'one_shot_1000_predict_gain_v2_20261031'
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'reports' / TAG


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(value):
    return '未提供' if value is None else f'{float(value):.6f}'


def interval(value):
    if value is None:
        return '无开发候选S；未启动S晋级检验'
    return f"均值差 {number(value['mean'])}，95% CI [{number(value['CI_low'])}, {number(value['CI_high'])}]，胜/平/负 {value['wins']}/{value['ties']}/{value['losses']}"


def markdown_table(fields, records):
    return ['| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |'] + [
        '| ' + ' | '.join(str(v) for v in record) + ' |' for record in records]


def main():
    started = time.time()
    cpu = time.process_time()
    development = read(OUT / 'development_decision.json')
    confirmation = read(OUT / 'confirmation_decision.json')
    ledger = read(OUT / 'call_ledger.json')
    cost = read(OUT / 'complete_process_tree_costs.json')
    domain = read(OUT / 'candidate_domain_audit.json')
    local = read(OUT / 'local_handoff_audit.json')
    provenance = read(OUT / 'prediction_provenance_audit.json')
    assert domain['status'] == 'PASS_INDEPENDENT_DOMAIN_RECONSTRUCTION'
    assert local['status'] == 'PASS_LOCAL_INDEPENDENT_HANDOFF_PROJECTION'
    assert provenance['status'] == 'PASS_NATIVE_PREDICTION_PROVENANCE_AND_GENERATION_RISK'
    assert (ROOT / 'runs' / TAG / 'PARKED').exists()
    assert not (ROOT / 'runs' / TAG / 'DONE').exists()
    matrix = rows(OUT / 'matrix_summary.csv')
    fixture_records = []
    for directory in [HERE, HERE / 'recovered/evidence' / TAG]:
        for path in directory.glob('CPU_RULE_TESTS*.json'):
            value = read(path)
            if value not in fixture_records:
                fixture_records.append(value)
    fixtures_passed = sum(r['status'] == 'PASS_CPU_RULES' for r in fixture_records)
    assert fixtures_passed == 6
    risk_total = ledger['risk_fits_attempted'] + fixtures_passed
    assert risk_total <= 800
    accounting = {
        'status': 'COMPLETE_COST_SCOPE_RECONCILIATION',
        'formal_ledger': ledger,
        'isolated_CPU_fixture_RF_fits': fixtures_passed,
        'total_RF_fits_including_isolated_fixtures': risk_total,
        'RF_fit_limit': 800,
        'unique_fixture_records': fixture_records,
        'CPU_test_body_seconds': sum(r['CPU_seconds'] for r in fixture_records),
        'CPU_test_body_wall_seconds': sum(r['wall_seconds'] for r in fixture_records),
        'complete_successful_supervised_tree': cost,
        'bootstrap_attempt_0000_model_calls': 0,
        'bootstrap_attempt_0000_CPU_seconds': None,
        'unmetered_setup_and_operator_CPU_seconds': None,
        'all_task_CPU_seconds': None,
        'monetary_cost': None,
        'nested_cost_files_are_not_additive': True,
        'new_model_calls': 0,
    }
    for name in ['auxiliary_analysis_receipt', 'candidate_domain_audit', 'prediction_provenance_audit', 'local_handoff_audit']:
        accounting[name] = read(OUT / (name + '.json'))
    accounting['post_terminal_full_CPU_process_tree'] = read(OUT / 'post_terminal_CPU_process_costs.json')
    assert accounting['post_terminal_full_CPU_process_tree']['status'] == 'COMPLETE_POST_TERMINAL_CPU_AUDITS'
    accounting['post_terminal_local_controller'] = read(HERE / 'post_terminal_CPU_controller_costs.json')
    for name in ['archive_transfer_costs', 'archive_extraction_costs']:
        accounting[name] = read(HERE / (name + '.json'))
    accounting['native_completed_cell_CPU_audit'] = read(HERE / 'native_completed_cell_CPU_audit.json')
    accounting['additional_CPU_contracts'] = dict(read(HERE / 'additional_CPU_contracts.json'), CPU_seconds=None, wall_seconds=None)
    inventory = read(HERE / 'recovery_inventory.json')
    accounting['archive_packing'] = {k: inventory[k] for k in ['packing_wall_seconds', 'packing_CPU_seconds']}
    (OUT / 'cost_scope_reconciliation.json').write_text(json.dumps(accounting, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    method_names = {'R': 'Q域均匀随机', 'G': '固定T低预测值优先', 'D': '代表性与去冗余', 'V': '训练子集敏感性加权覆盖', 'E': '训练内折外误差风险加权覆盖'}
    selected = development['selected_S']
    adopted = confirmation['adopted_method']
    lines = ['# 预测增益优先1000条候选v2：结果与测量交接准备', '',
             f"主名单采用 **{adopted}：{method_names[adopted]}**。开发唯一候选S为{selected if selected else '无'}，确认判定为{'通过' if confirmation['confirmation_passed'] else '未通过'}。主名单1000条＝900条未来训练候选＋原R100，状态READY_FOR_REVIEW / PARKED，协议PENDING_PROTOCOL。", '',
             '## 开发与确认结果', '',
             '开发为每类划分30种子、三种预算、五种方法，共900个新增后评价单元。确认使用预登记的每类100个新种子，固定开发唯一S与R/G，重复方法只计算一次。所有方法先保存完整查询批次，再取得所选旧表标签；选择器不接收测试H或未查询U的标签。', '',
             '开发主要场景为按A分组的L400＋900；同时要求随机L400相对R的平均差不低于−0.01。', '']
    lines += markdown_table(['规则', '开发分组新增后Sp', '分组相对R', '随机相对R', '开发合格'], [
        [method, number(value['group_post_spearman_mean']), number(value['group']), number(value['random']), '是' if method in development['candidate_set'] else '否']
        for method, value in development['comparisons_to_R'].items()])
    lines += ['', f"确认主要优效：{interval(confirmation['primary_group_L400'])}。", '',
              f"确认随机非劣：{interval(confirmation['random_L400_noninferiority'])}。", '',
              '主要优效要求均值和区间下界均大于0，随机非劣要求区间下界不低于−0.01；两项共同决定采用S，否则采用Q域均匀随机900条。不按确认结果改选第二名。相对G的区间为描述性结果，不增设晋级门槛。', '',
              '确认各场景的均值：', '']
    lines += markdown_table(['划分', '初始标签', '方法', '种子', '新增后Sp', 'Sp学习增量', 'MAE', 'RMSE'], [
        [r['phase'], r['initial_size'], r['method'], r['seeds'], *[number(r[k]) for k in ['spearman', 'learning_increment', 'mae', 'rmse']]]
        for r in matrix if r['stage'] == 'confirmation'])
    lines += ['', '完整配对均值差、中位数、95%区间、种子胜平负与正收益集中度见confirmation_paired_results.csv及confirmation_decision.json。分层结果、各测试A出现频数与次要发现指标分别见auxiliary_strata_summary.csv、test_A_frequency.csv、secondary_discovery_per_seed.csv；这些结果不参与改选方法。', '',
              '## 1000条如何产生', '',
              '共同代理为固定TabICLv2＋48列P12，FP32、8视图原生均值；none/power、latin、outlier4，AMP/FA3/TF32/KV关闭。未微调、选特征或新增模型比较臂。正式候选预测使用完整2004条D0与种子20261030。回放各折只使用本折L建立上下文。', '',
              f"有限P2包含v1完整合法池、Q域随机100000条、全部1024种A各32个不同B的提案及原174家族成员；去重与排除后为{domain['P2_unique']}条。独立UQ8192作为D/V/E的无标签覆盖参考。没有遍历4^12＝16777216种完整组合。", '',
              f"本次900条按{adopted}选择。" + ('随机900条直接从合法Q域抽取，排除D0、R100及真实已提交序列，未从偏向近邻的P2随机抽样。' if adopted == 'R' else '仅使用已确认的固定规则，不增加机制或家族硬配额。'), '',
              '原R100保持原candidate_id、完整序列、抽样顺序及外测身份；不进入900条训练候选。家族与机制来源自然入选时保留注释。174家族约束对照由174条家族成员＋726条同规则候选＋同一R100构成，仅作无标签诊断，不是第二份测量任务。', '',
              '各名单无标签比较：', '']
    lines += markdown_table(['名单', '总数', '非R', 'A种类', 'B种类', '新A种类', '非R预测均值', '相对D0距离分布'], [
        [r['list'], r['total'], r['train_candidates'], r['unique_A'], r['unique_B'], r['new_A'], number(r['prediction_mean']), r['distance_counts']]
        for r in rows(OUT / 'unlabelled_list_comparison.csv')])
    lines += ['', '名单重合数量见list_overlap.json；它包含共同R100，比较训练候选时须扣除这100条。预测分布与几何覆盖均为无标签描述，不能解释为已测训练增益。', '',
              '## 独立审计与交接文件', '',
              '开发和确认由独立CPU程序直接读取保存输入、八视图、选择顺序及评价数组，复算全部指标和决定；几何批次通过独立惰性贪心完整复选。候选域审计另行重建随机流、P2来源和UQ。本地审计直接核对活动原表、v1原R100及9项冻结记录，未通过修改冻结基线满足检查。', '',
              '主名单文件位于main/：candidates_1000.csv、candidates_1000.fasta、measurement_order.csv、labels_return_template.csv、family_annotations.csv、R100_frozen.json、manifest.json。空白返回模板含failure_reason、QC、协议、job、构象、种子和修订链字段；真实gbsa及dock均为空。', '',
              '数据集旁的主名单副本：data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv。原v1待测CSV保留，两版是备选设计，不合并提交。', '',
              f"candidate_prediction_source_mapping.csv连接每条交付序列、冻结candidate_id、内部查询ID及原始预测块位置，原R100身份保持不变。完整原始数组通过development/、confirmation/、generation/目录检索；完整恢复归档和逐文件清单位于evidence/本任务目录。原始模型数组全部恢复，远端单独保留的派生距离文件为{len(inventory['derived_remote_only'])}个。", '',
              'v2使用独立batch_id与未绑定协议身份。本批没有实际提交、真实标签接收、R揭示或未来新增标签模型训练。v1协议与标签接口保持原状态，不能把v1批次命令直接套到v2。', '',
              '## 成本', '']
    lines += markdown_table(['项目', '尝试/计费', '完成', '上限'], [
        ['模型权重加载', ledger['model_loads_attempted'], ledger['model_loads_completed'], 4],
        ['独立训练上下文', ledger['contexts_attempted'], ledger['contexts_completed'], 11000],
        ['预测块', ledger['predicts_attempted'], ledger['predicts_completed'], 72000],
        ['计费视图', ledger['views_charged'], ledger['views_completed'], 576000],
        ['正式风险RF拟合', ledger['risk_fits_attempted'], ledger['risk_fits_completed'], 800],
        ['含隔离CPU样例的全部RF拟合', risk_total, risk_total, 800]])
    lines += ['', f"成功执行树墙钟{cost['wall_seconds']/3600:.3f}小时，CPU合计{cost['CPU_seconds']/3600:.3f}核时；任务GPU采样峰值{cost['peak_task_GPU_NVML_GiB']:.3f} GiB，进程树RSS采样峰值{cost['peak_tree_RSS_GiB']:.3f} GiB。包含标准运行器、模型、审计、资源采样及原始报告打包。阶段子账是嵌套分项，不重复相加。", '',
              f"隔离CPU规则测试共有{len(fixture_records)}个唯一运行记录，其中{fixtures_passed}次通过；测试体合计CPU {accounting['CPU_test_body_seconds']:.3f}秒。另有保存数组分析、域审计、传输、解包与本地审计费用，详见cost_scope_reconciliation.json。早期零模型调用的启动失败CPU及部分准备/操作者CPU未计量，任务全程CPU总额保持缺失；货币单价未提供，金额不填0。历史失败证据保留于evidence，正式失败尝试不退款、不重置累计账或截止时间。", '',
              '## 适用边界与待确认信息', '',
              '这些区间描述固定2004条表上的重复划分和随机源变化；100种子不是100个独立外部数据集。按A分组测试衡量旧表内未查询A的外推，不能直接证明整个Q域的泛化，也没有实测“完整2004条训练后新增900条”的收益。UQ8192是Q域目标的无标签近似。统计通过本身不等于重要收益，不承诺Spearman达到0.60。', '',
              '仍待测量团队确认准确protocol_id、与旧标签一致的计算口径、能量单位和最小化方向、构象产生与聚合、QC通过标准、失败原因、重算及修订规则。确认后需为v2另行绑定真实协议；当前保持PENDING_PROTOCOL / PARKED，真实gbsa为空。未来R100仅在新旧固定T及各自R预测记录冻结后受控揭示。']
    if adopted == 'R':
        lines += ['', '候选CSV中的pred_gbsa是名单预览，R预测随交付附加查询集合保存。未来R评价记录应明确共同查询集合、排序和分块，并冻结新旧T各自预测；模型或查询身份不同的预测保留为独立来源。']
    report = OUT / '审阅报告_预测收益与测量交接.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    package = OUT / '预测增益优先1000条候选v2_完整审阅包.zip'
    with zipfile.ZipFile(package, 'x', zipfile.ZIP_DEFLATED) as archive:
        for folder in ['main', 'family_control_NOT_FOR_MEASUREMENT']:
            for path in (OUT / folder).rglob('*'):
                if path.is_file():
                    archive.write(path, path.relative_to(OUT))
        for path in OUT.iterdir():
            if path.is_file() and path.suffix in ['.json', '.csv', '.md']:
                archive.write(path, path.name)
        for path in (ROOT / 'configs/experiments' / TAG).iterdir():
            if path.is_file():
                archive.write(path, 'frozen_config/' + path.name)
        for path in (ROOT / 'scripts/reproduction' / TAG).glob('*.py'):
            archive.write(path, 'source/' + path.name)
        archive.write(ROOT / 'tests/test_predict_gain_v2_20261031.py', 'tests/test_predict_gain_v2_20261031.py')
        for name in ['auxiliary_saved_array_analysis.py', 'candidate_domain_audit.py', 'prediction_provenance_audit.py', 'post_terminal_cpu_audits.py', 'promote_and_verify.py', 'final_review_materials.py']:
            archive.write(HERE / name, 'audit_source/' + name)
        for name in ['P2_candidates.csv', 'P2_sources.json', 'source_draws.json', 'UQ8192.json', 'selection.json', 'all_predictions.json']:
            archive.write(OUT / 'generation' / name, 'generation/' + name)
        archive.write(HERE / 'recovery_inventory.json', 'recovery_inventory.json')
    receipt = {'status': 'READY_FOR_REVIEW', 'run_marker': 'PARKED', 'protocol_id': 'PENDING_PROTOCOL',
               'new_model_calls': 0, 'report': str(report), 'package': str(package),
               'wall_seconds': time.time() - started, 'CPU_seconds': time.process_time() - cpu}
    (OUT / 'final_review_materials_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
