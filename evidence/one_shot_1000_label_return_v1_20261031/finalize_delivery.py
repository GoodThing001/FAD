"""Assemble the read-only handoff supplement and measured CPU cost scopes."""
import csv
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
TAG = 'one_shot_1000_design_v1_20261030'
TASK = 'one_shot_1000_label_return_v1_20261031'
EVIDENCE = Path(__file__).resolve().parent
OUT = ROOT / 'reports' / TASK


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    audit = read(EVIDENCE / 'independent_audit_result.json')
    if audit['failed_checks']:
        raise SystemExit('Independent audit failed')
    test_paths = sorted(EVIDENCE.glob('cpu_tests_*.json'))
    latest = read(test_paths[-1])
    if latest['status'] != 'PASS':
        raise SystemExit('CPU tests failed')
    costs = []
    sources = [('CPU_tests', p) for p in test_paths]
    sources += [('actual_preparation', EVIDENCE / 'prepare_receipt.json')]
    sources += [('independent_audit', p) for p in sorted((EVIDENCE / 'audit_history').glob('independent_audit_result_*.json'))]
    sources += [('independent_audit', EVIDENCE / 'independent_audit_result.json')]
    for stage, path in sources:
        item = read(path)
        costs.append({'stage': stage, 'source': str(path.relative_to(ROOT)),
                      'wall_seconds': item['process_start_to_receipt_wall_seconds'],
                      'self_CPU_seconds': item['self_CPU_seconds_through_receipt'],
                      'scope': 'single CPU process startup through receipt measurement; excludes subsequent shutdown',
                      'model_calls_added': 0, 'monetary_cost': ''})
    cost_file = OUT / 'additional_CPU_cost_scopes.csv'
    with cost_file.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(costs[0]))
        writer.writeheader()
        writer.writerows(costs)
    cpu = sum(r['self_CPU_seconds'] for r in costs)
    wall = sum(r['wall_seconds'] for r in costs)
    cp = ROOT / 'runs' / TAG / 'checkpoints'
    protocol = read(cp / 'protocol_binding.json')
    state = read(cp / 'label_returns_v1/state.json')
    ledger = read(ROOT / 'reports' / TAG / 'call_ledger.json')
    report = f'''# 1000条候选测量交接与标签返回接口交付

日期：2026-10-31。真实批次继续PENDING_PROTOCOL / PARKED。1000条候选、R100、五锚点、覆盖家族、原预测和选择记录保持不变。

## 已交付接口与材料

- 专用CPU命令：prepare、receive、export-nonr、freeze-evaluation、reveal-r。
- 新版1000行空白返回模板，增加failure_reason、result_revision、supersedes_revision、revision_reason；旧revision_0000及原模板保留。
- 测量团队协议确认表，准确协议ID、单位、原标签计算口径、构象、QC、失败及重算预算待确认。
- 版本化冻结请求和模型记录模板。模板status为TEMPLATE_ONLY，不能直接作为真实冻结记录使用。
- 本次CPU测试、独立审计及费用范围记录。

完整操作说明见docs/项目记录/1000条候选测量交接与标签返回接口_20261031.md。

## 实际可调用命令

真实协议批准后使用标准运行器的--resume-run和--pin-protocol，返回handoff_directory确定有效交接版本。随后通过以下专用入口操作：

```powershell
python -m scripts.reproduction.one_shot_1000_label_return_v1_20261031.cli prepare
python -m scripts.reproduction.one_shot_1000_label_return_v1_20261031.cli receive --input "<本次返回CSV>"
python -m scripts.reproduction.one_shot_1000_label_return_v1_20261031.cli export-nonr --output "<新的非R有效标签CSV>"
python -m scripts.reproduction.one_shot_1000_label_return_v1_20261031.cli freeze-evaluation --record "<已填好的冻结请求JSON>"
python -m scripts.reproduction.one_shot_1000_label_return_v1_20261031.cli reveal-r --freeze-id "<已登记freeze_id>" --output "<独立评价目录中的R揭示CSV>"
```

当前实际只执行prepare。真实标签接收0、R揭示0、模型调用0、GBSA/MD作业0、测量提交0。通用--ingest入口保持原限制。

## 接收与修订规则

按冻结candidate_id及完整sequence核对身份；协议须与当前批准协议一致，PENDING_PROTOCOL拒收结果。文件内重复ID、未知ID、序列或协议错配均拒绝。整批校验通过后落库，部分返回保留其余pending。

pass要求QC pass与有限真实gbsa；fail要求QC fail、明确failure_reason和空gbsa。首次结果revision=1，已有结果必须按下一修订号、supersedes_revision和revision_reason显式更正。重算沿用原ID和序列，原失败及历史结果保留。重复提交已有初始结果不会静默覆盖。

分流依据冻结R清单。非R有效标签可导出；R真值、失败原因及修订记录保存于sealed_R目录。普通回执仅包含数量，不含R真值或发现统计。非R导出和冻结记录登记均不读取R真值。

揭示须明确调用reveal-r，核对两模型冻结记录、各100条R预测、当前非R训练快照及1000条终态。非R标签变更会使旧训练快照失效。一次揭示后固定模型对，后续修订须单独审定评价变更。

## CPU测试与独立审计

最终{latest['tests']}项CPU测试通过，失败0、错误0。测试覆盖实际CLI路由、部分返回、pending保留、pass/fail数值与原因、重复/错配拒绝、修订链、R分流及日志、协议锁定、非R导出、冻结记录与受控揭示。标签、测试协议和揭示记录均只在隔离副本。

独立审计{audit['checks']}项通过。审计直接读取原冻结记录、模板、元数据、隔离返回历史、非R导出和封存结果，未调用实现中的同一校验函数。旧478项科学审计仅复用，本次科学复算重跑0。

原累计账保持加载1、上下文1、预测417、计费视图3336；新模型调用0。实际接收state为received_total={state['received_total']}、pending_total={state['pending_total']}，没有真实模型冻结或R揭示记录。

## 新增CPU费用范围

保存的CPU测试、准备和独立审计进程，累计启动至记账点墙钟{wall:.6f}秒、self CPU {cpu:.6f}秒。全部为分离的CPU进程，内部test_body时间不与父级重复相加；逐进程见additional_CPU_cost_scopes.csv。

该合计覆盖已保存进程计量，不是本次工作的完整人工或端到端费用。实现、阅读、文档及打包未独立计量，保持缺失；货币单价未知。原完整进程树CPU成本缺口保持原判定，未补填或改写历史费用。

## 待确认与适用限制

protocol_id仍为{protocol['protocol_id']}，批准列表为空。测量团队须确认与D0一致的能量定义、单位、软件/力场/溶剂参数、构象汇总、QC门槛、失败终态、重算授权与预算，再绑定真实协议。

R隔离采用本地文件和流程分工，原始混合返回文件及sealed_R由评估保管人保管；普通研究者使用非R导出与普通回执。它不提供同一操作系统账户内的强制访问边界。冻结接口校验已有记录与预测文件，不执行模型数值验证。

候选交接可以继续审阅；真实批次尚未接收或揭示任何测量结果，仍保持PENDING_PROTOCOL / PARKED。
'''
    (OUT / '交付与独立审计.md').write_text(report, encoding='utf-8')
    receipt = {'status': 'COMPLETE_HANDOFF_AND_LABEL_RETURN_INTERFACE',
               'protocol_id': protocol['protocol_id'], 'run_marker': 'PARKED',
               'candidate_count': 1000, 'R_count': 100,
               'model_calls_added': 0, 'real_received_labels': 0, 'real_R_revealed': False,
               'measurement_submissions': 0, 'GBSA_MD_jobs': 0,
               'CPU_tests': latest['tests'], 'independent_checks': audit['checks'],
               'scientific_checks_reused': 478, 'scientific_checks_rerun': 0,
               'original_call_ledger': ledger, 'measured_CPU_processes': len(costs),
               'measured_process_wall_sum_seconds': wall, 'measured_self_CPU_sum_seconds': cpu,
               'complete_task_CPU_seconds': None,
               'return_template': str(OUT / 'revision_0000/labels_return_template_v1.csv')}
    (OUT / 'delivery_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    package = OUT / '测量交接准备与标签返回接口_交付包.zip'
    if package.exists():
        raise SystemExit('Delivery package already exists')
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in OUT.rglob('*'):
            if path.is_file() and path != package:
                archive.write(path, path.relative_to(OUT).as_posix())
        guide = ROOT / 'docs/项目记录/1000条候选测量交接与标签返回接口_20261031.md'
        archive.write(guide, '接口使用说明.md')
        archive.write(EVIDENCE / 'independent_audit_result.json', 'audit/independent_audit_result.json')
        archive.write(EVIDENCE / 'independent_checks.json', 'audit/independent_checks.json')
        archive.write(test_paths[-1], 'audit/CPU_test_result.json')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
