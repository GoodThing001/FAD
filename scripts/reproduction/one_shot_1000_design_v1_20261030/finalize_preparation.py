"""Freeze exact source identity, calendar budget and implementation conventions."""
from datetime import datetime,timezone,timedelta
import hashlib
import platform
import shutil
import sys
import time
import psutil
from .common import ROOT,OUT,CFG,EVIDENCE,TAG,read,write

def main():
    assert read(EVIDENCE/'CPU_RULE_TESTS_PASS.json')['status']=='PASS_CPU_RULES'
    start=datetime.fromisoformat('2026-10-30T16:03:06.412+00:00').timestamp()
    write(OUT/'execution_resource_manifest.json',{'status':'PREPARED_PENDING_IMMEDIATE_GPU_ADMISSION','identity_root':'/home/hzeng/project/FAD_REFRESH_20261021',
        'execution_workspace':'/home/hzeng/project/FAD_ONE_SHOT_1000_V1_20261030','python':'/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python',
        'physical_GPU_index':1,'task_start_unix':start,'task_start_beijing':'2026-10-31T00:03:06.412+08:00','task_start_evidence':'current chat user request timestamp',
        'task_deadline_unix':start+24*3600,'task_deadline_beijing':datetime.fromtimestamp(start+24*3600,timezone(timedelta(hours=8))).isoformat(),
        'model_wall_limit_seconds':6*3600,'model_deadline_unix':None,'GPU_limit_rule':'min(28 GiB, immediate free GPU GiB minus 2 GiB, physical total GiB)',
        'RSS_limit_GiB':24,'CPU_numeric_threads_limit':2,'GPU_model_processes_limit':1,'model_load_attempts_limit':1,'context_attempts_limit':1,
        'predict_attempts_limit':480,'charged_views_limit':3840,'block_rows_limit':256,'failed_attempts_refunded':False,'automatic_retry':False})
    spec=read(CFG/'scorer.json')['TabICL'];base=ROOT/spec['source_path']
    files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((base/'src').rglob('*.py'))}
    write(OUT/'source_identity.json',{'source_commit':spec['source_commit'],'files':files,'purpose':'verify exact frozen numerical implementation before the single model load'})
    write(EVIDENCE/'local_resources.json',{'sample_unix':time.time(),'hostname':platform.node(),'python':sys.executable,'logical_CPUs':psutil.cpu_count(),
        'available_RAM_GiB':psutil.virtual_memory().available/2**30,'project_free_disk_GiB':shutil.disk_usage(ROOT).free/2**30,'GPU_available':False,'role':'CPU preparation and saved-array verification'})
    (CFG/'implementation_conventions.md').write_text('''# 冻结v1.0的确定性实现约定

本文件固定未指定底层抽签调用顺序的实现细节，数值调用前保存。

## 随机流与排序

R每次生成12个0–3整数，按ACGU转为编码并拒绝已知、已提交、已抽项。R的抽取次序独立保存；查询仍按ACGU排序。D0训练按candidate_id排序，所有查询按12位ACGU编码排序后切256条块。每个序列只预测一次，跨集合复用。

覆盖PCG64流先按来源A字典序为每个至少3背景来源选第一个B，再贪心最大化最小B距离选第二、第三B；之后产生来源平局排列，按该排列为各来源产生新A排列。多来源新A按来源轮转遍历的最先处理来源归属，保存其他来源。正式选家族时先补G/M已有成员，再按已安排家族数、固定来源平局序和固定新A序选择。已见A覆盖与三背景基本家族完成后，节余从已见A开始与新家族轮流分配。家族不可拆分；末尾1–2席按已选家族次序补第四、第五背景。家族背景距离平局按B字典序，不看标签或预测。

每锚点随机双点在ACGU排序的合法剩余双点数组上用独立SeedSequence抽无放回索引。定向双点先满足预测障碍条件，优先不同位点对，不足从其余双点以相同规则补足。提交次序为选择顺序R→G→M→C的1000条数组经PCG64固定流置换。

## 验收与状态

独立CPU实现重建完整P来源、R抽样、锚点、双点及覆盖逐步选择。所有原始8视图及聚合使用atol=rtol=1e-5复算。保存训练状态基线及每块后状态，逐数组比较。一个GPU模型进程复用一个上下文；尝试先入累计账，失败不退款、不重启。完整候选包验收后退出3，主运行PARKED，state为awaiting_labels。
''',encoding='utf-8')
    print('Prelaunch calendar, numerical identity and resource contract saved; model calls=0',flush=True)

if __name__=='__main__':main()
