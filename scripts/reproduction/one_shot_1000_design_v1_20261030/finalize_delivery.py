"""Recover review files, independently audit locally, and assemble delivery costs."""
import csv
import json
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from .common import ROOT,OUT,EVIDENCE,CFG,TAG,POSITIONS,read,write,table

def main():
    started=time.time();cpu=time.process_time();staging=EVIDENCE/'recovered';remote_out=staging/'reports'/TAG
    assert read(remote_out/'process_costs.json')['return_code']==3
    assert read(staging/'runs'/TAG/'PARKED')['acceptance_ok']
    for source in remote_out.rglob('*'):
        if not source.is_file():continue
        dest=OUT/source.relative_to(remote_out);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if dest.read_bytes()==source.read_bytes():continue
            saved=EVIDENCE/'local_preparation'/source.relative_to(remote_out);saved.parent.mkdir(parents=True,exist_ok=True)
            assert not saved.exists();shutil.copy2(dest,saved)
        shutil.copy2(source,dest)
    shutil.copytree(staging/'runs'/TAG,ROOT/'runs'/TAG)
    shutil.copy2(staging/'evidence'/TAG/'independent_review.json',EVIDENCE/'remote_independent_review.json')
    from .audit import main as audit
    audit()
    reference=read(OUT/'prepared.json')['reference']['reference_sequence']
    rows=list(csv.DictReader((OUT/'candidates_1000.csv').open(encoding='utf-8-sig')))
    for row in rows:
        seq=row['sequence'];changed=[p for p in POSITIONS if seq[p-1]!=reference[p-1]]
        row['changed_positions_from_reference']=changed
        row['substitutions_from_reference']=[f'{reference[p-1]}{p}{seq[p-1]}' for p in changed]
        assert sum(seq[i]!=reference[i] for i in range(149))==len(changed)
    table(OUT/'candidates_1000.csv',rows)
    groups=read(OUT/'model_stage_costs.json');cost=read(OUT/'process_costs.json');prep=read(OUT/'prepared.json');cpu_local=read(EVIDENCE/'CPU_RULE_TESTS_PASS.json');cpu_remote=read(EVIDENCE/'remote_CPU_RULE_TESTS_PASS.json');remote_review=read(EVIDENCE/'remote_independent_review.json');local_review=read(EVIDENCE/'independent_review.json');recovery=read(EVIDENCE/'recovery_receipt.json')
    cost['known_CPU_subtotal_seconds']=cost['runner_tree_CPU_seconds']+cost['supervisor_self_CPU_seconds']
    cost['resource_sampling_subprocess_CPU_seconds']=None
    cost['complete_tree_CPU_seconds']=None
    cost['scope']='complete execution tree wall and sampled peaks; CPU subtotal is runner subtree plus supervisor self; resource-sampling child CPU is missing'
    write(OUT/'process_costs.json',cost)
    resource=read(OUT/'execution_resource_manifest.json');resource['status']='EXECUTION_COMPLETED_WITHIN_LIMITS';resource['finished_unix']=cost['finished_unix'];write(OUT/'execution_resource_manifest.json',resource)
    stages=[{'stage':'local_candidate_preparation','scope':'separate before inference; D0, R, P0, source snapshots','wall_seconds':prep['wall_seconds'],'CPU_seconds':prep['CPU_seconds'],'CUDA_ms':None},
        {'stage':'local_CPU_rules','scope':'separate before inference; synthetic predictions','wall_seconds':cpu_local['wall_seconds'],'CPU_seconds':cpu_local['CPU_seconds'],'CUDA_ms':None},
        {'stage':'frozen_environment_CPU_rules','scope':'separate before inference; synthetic predictions','wall_seconds':cpu_remote['wall_seconds'],'CPU_seconds':cpu_remote['CPU_seconds'],'CUDA_ms':None},
        {'stage':'complete_execution_process_tree','scope':cost['scope'],'wall_seconds':cost['complete_tree_wall_seconds'],'CPU_seconds':None,'CUDA_ms':None},
        {'stage':'runner_process_subtree','scope':'nested within complete tree; all model, selection, export and remote audit CPU','wall_seconds':None,'CPU_seconds':cost['runner_tree_CPU_seconds'],'CUDA_ms':None},
        {'stage':'supervisor_self','scope':'nested within complete tree; excludes resource-sampling child processes','wall_seconds':None,'CPU_seconds':cost['supervisor_self_CPU_seconds'],'CUDA_ms':None},
        {'stage':'resource_sampling_subprocesses','scope':'nested within complete tree; CPU not independently recorded','wall_seconds':None,'CPU_seconds':None,'CUDA_ms':None}]
    for kind in ['weight_load','fit_context','predict']:
        items=[g for g in groups if g['stage']==kind]
        stages.append({'stage':kind,'scope':'nested within complete execution; do not add to parent','wall_seconds':sum(g['wall_seconds'] for g in items),
            'CPU_seconds':None if any('CPU_seconds' not in g for g in items) else sum(g['CPU_seconds'] for g in items),'CUDA_ms':None if any('CUDA_ms' not in g for g in items) else sum(g['CUDA_ms'] for g in items)})
    stages.extend([{'stage':'remote_independent_CPU_review','scope':'nested within complete execution; no model calls','wall_seconds':remote_review['wall_seconds'],'CPU_seconds':remote_review['CPU_seconds'],'CUDA_ms':None},
        {'stage':'archive_transfer_and_extraction','scope':'separate after complete execution; includes archive preparation','wall_seconds':recovery['transfer_and_extract_wall_seconds'],'CPU_seconds':None,'CUDA_ms':None},
        {'stage':'local_independent_CPU_review','scope':'separate after artifact recovery; no model calls','wall_seconds':local_review['wall_seconds'],'CPU_seconds':local_review['CPU_seconds'],'CUDA_ms':None}])
    table(OUT/'lifecycle_stage_costs.csv',stages)
    from .delivery import report
    report()
    path=OUT/'交付报告.md';text=path.read_text(encoding='utf-8');lines=['','## 完整费用与资源记录','', '|阶段|墙钟秒|CPU秒|CUDA毫秒|范围|','|---|---:|---:|---:|---|']
    fmt=lambda v:'缺失' if v is None else f'{v:.6f}'
    for row in stages:lines.append('|'+row['stage']+'|'+fmt(row['wall_seconds'])+'|'+fmt(row['CPU_seconds'])+'|'+fmt(row['CUDA_ms'])+'|'+row['scope']+'|')
    lines+=['',f"完整执行进程树墙钟{cost['complete_tree_wall_seconds']:.6f}秒，已测CPU小计{cost['known_CPU_subtotal_seconds']:.6f}秒；采样RSS峰值{cost['peak_tree_RSS_GiB_sampled']:.6f} GiB，任务NVML显存峰值{cost['peak_model_NVML_GiB_sampled']:.6f} GiB。",'',
        'GPU资源采样子进程CPU、权重加载CPU分量及归档传输CPU保持缺失；完整树CPU总数因此留空。已包含的父级范围与内部阶段分别列出。实现与证据阅读没有独立CPU计量，任务起点至交付的日历时间另记录于delivery_receipt.json。全部真实新标签和测量费用当前为空。','',
        '## 来源对账','', '机制邻域的预算归属按关系行计数；若同一序列对应多个锚点，这些关系不新增测量名额。','', '|归属|机制关系行数|','|---|---:|']
    for k,v in read(OUT/'source_accounting.json')['mechanism_ownership'].items():lines.append(f'|{k}|{v}|')
    lines+=['','## 锚点预测与邻域组成','',
        '层级1为实测最低10%中的预测停滞亲本，层级2为扩至最低20%的其余预测停滞亲本，层级3为最低20%中的近停滞候选。间隙为单点最低预测减亲本预测，双方均为模型预测。','',
        '|锚点|亲本预测|完整单点最低预测|间隙|已有实测单点|满足预测障碍条件的定向双点|','|---|---:|---:|---:|---:|---:|']
    mechanism=read(OUT/'selection.json')['mechanism']
    for anchor in read(OUT/'anchors.json'):
        mm=[r for r in mechanism if r['anchor_index']==anchor['anchor_index']];singles=[r for r in mm if r['role']=='single']
        lines.append(f"|{anchor['anchor_index']}|{anchor['pred_gbsa']:.6f}|{min(r['pred_gbsa'] for r in singles):.6f}|{anchor['gap']:.6f}|{sum(r['existing_D0'] for r in singles)}|{sum(bool(r['barrier_condition']) for r in mm if r['role']=='directed_double')}/2|")
    lines+=['','原始远端归档、逐文件回收范围及本地完整数组复核分别保存；本地复核不加载模型。','']
    path.write_text(text+'\n'.join(lines),encoding='utf-8')
    required=['candidates_1000.csv','candidates_1000.fasta','measurement_order.csv','anchors.csv','mechanism_neighborhoods.csv','coverage_families.csv','labels_return_template.csv','evaluation_protocol.md','交付报告.md','selection_order.csv','coverage_selection_trace.csv','pool_provenance.csv','all_predictions.csv','source_accounting.json','pool_counts.json','call_ledger.json','lifecycle_stage_costs.csv','process_costs.json','execution_resource_manifest.json','READY_FOR_REVIEW.json']
    archive=OUT/'候选1000条_审阅交付包.zip';assert not archive.exists()
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name in required:z.write(OUT/name,arcname=name)
        z.write(EVIDENCE/'independent_review.json',arcname='independent_CPU_review.json')
        z.write(EVIDENCE/'remote_independent_review.json',arcname='remote_independent_CPU_review.json')
        z.write(CFG/'implementation_conventions.md',arcname='implementation_conventions.md')
    # Validate the final presentation projection against the frozen selected IDs and values.
    final=list(csv.DictReader((OUT/'candidates_1000.csv').open(encoding='utf-8-sig')))
    assert len(final)==1000 and len({r['sequence'] for r in final})==1000
    assert all(r['gbsa']=='' and r['protocol_id']=='PENDING_PROTOCOL' for r in final)
    assert all(json.loads(r['changed_positions_from_reference'])==[p for p in POSITIONS if r['sequence'][p-1]!=reference[p-1]] for r in final)
    ledger=read(OUT/'call_ledger.json');review=read(EVIDENCE/'independent_review.json');resource=read(OUT/'execution_resource_manifest.json')
    write(OUT/'delivery_receipt.json',{'status':'READY_FOR_REVIEW','run_marker':'PARKED','state':'awaiting_labels','rows':1000,'quotas':dict(Counter(r['exclusive_layer'] for r in final)),
        'call_ledger':ledger,'independent_CPU_review':review['status'],'model_calls_during_delivery':0,'measurement_submissions':0,'protocol_id':'PENDING_PROTOCOL',
        'task_calendar_wall_seconds':time.time()-resource['task_start_unix'],'delivery_finalization_wall_seconds':time.time()-started,'delivery_finalization_CPU_seconds':time.process_time()-cpu,
        'review_zip':str(archive),'raw_archive':str(EVIDENCE/'delivery.tar.gz'),'finished_unix':time.time()})
    print(json.dumps(read(OUT/'delivery_receipt.json'),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
