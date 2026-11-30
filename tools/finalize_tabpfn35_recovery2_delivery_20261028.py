"""Close delivery scope and artifact links using terminal saved evidence."""
from pathlib import Path
import csv,json,re,time
ROOT=Path(__file__).resolve().parents[1];TAG='tabpfn35_native_recovery2_20261028';OUT=ROOT/'reports'/TAG
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
report=ROOT/'docs/汇报/独立TabPFN35原生回归与TabICL对照报告_20261028_续跑2.md'
decision=read(OUT/'stage_decision.json');assert decision['status']=='COMPLETE_DEVELOPMENT'
text=report.read_text(encoding='utf-8')
rows=['| 流程 | 单条与原批首条绝对差 | 相对差 |','| --- | --- | --- |']
for flow in ['T','P','C']:
    q=read(OUT/'actions'/('synthetic_'+flow)/'synthetic_comparison.json')
    rows.append(f"| {flow} | {q['single_vs_batch_absolute_difference']:.8g} | {q['single_vs_batch_relative_difference']:.8g} |")
text,count=re.subn(r'\| 流程 \| 单条与原批首条绝对差 \| 相对差 \|\n.*?\n\n','\n'.join(rows)+'\n\n',text,flags=re.S);assert count==1
transfer=read(ROOT/'evidence'/TAG/'delivery_20261028/transfer_receipt.json');recover=read(OUT/'delivery_review/local_recover_process_cost.json')
text+=f"\n证据交付成本：完成归档的SFTP传输{transfer['transfer_wall_seconds']:.3f}秒，解包脚本体墙钟{recover['wall_seconds']:.3f}秒、CPU {recover['CPU_seconds']:.3f}秒；这些与模型及部署成本分列。归档压缩没有完整独立CPU/墙钟计时，保持缺失。\n"
report.write_text(text,encoding='utf-8')
assert (ROOT/'runs'/f'{TAG}_execution'/'DONE').exists()
assert not (ROOT/'runs'/f'{TAG}_execution'/'FAILED').exists()
assert read(OUT/'local_independent_review.json')['status']=='PASS_COMPLETE_SAVED_RECORDS'
scope=read(OUT/'delivery_review/cost_scope_review.json');assert scope['status']=='PASS_ACTUAL_ROWS_AND_FULL_COST_SCOPE'
limits=read(ROOT/'configs/experiments'/TAG/'limits.json');calls=read(OUT/'call_ledger.json');finish=time.time()
assert calls['GPU_seconds']<=86400 and finish<=limits['original_absolute_deadline_unix']
links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'));missing=[]
for target in links:
    if '://' not in target and not (report.parent/target.split('#')[0]).resolve().exists():missing.append(target)
assert not missing,missing
snapshot=ROOT/'evidence'/TAG/'delivery_20261028/remote_snapshot/scripts/reproduction'/TAG
source_differences=[str(p.relative_to(snapshot)) for p in snapshot.glob('*.py') if p.read_bytes()!=(ROOT/'scripts/reproduction'/TAG/p.name).read_bytes()]
assert not source_differences,source_differences
value={'status':'COMPLETE_DEVELOPMENT_DELIVERED','finished_unix':finish,'original_started_unix':limits['started_unix'],'original_deadline_unix':limits['original_absolute_deadline_unix'],'conservative_original_task_elapsed_seconds':finish-limits['started_unix'],'human_wait_seconds':None,'frozen_limits_wait_fields_are_not_measured_wait_costs':True,'model_stage_seconds':calls['GPU_seconds'],'calls':calls,'accepted_main_outputs':180,'full_repeats':18,'cold_end_to_end_actions':18,'effective_actions':219,'physical_actions_including_two_historical_failures':221,'local_review':read(OUT/'local_independent_review.json')['status'],'cold_deployment_cost_qualification_evaluable':True,'separate_cost_component_timing_complete':False,'whole_research_CPU_seconds':None,'cost_missing_scope':scope['missing_separate_cost_components'],'report_relative_path':str(report.relative_to(ROOT)),'local_artifact_links_checked':len(links),'source_python_files_match_executed_package':True,'additional_model_calls_for_recovery_or_delivery':0,'confirmation_started':False,'finite_pool_T_unchanged':decision['finite_pool_T_unchanged'],'round12':decision['round12']}
path=OUT/'delivery_review/final_delivery_decision.json';assert not path.exists();path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(value,ensure_ascii=False))
