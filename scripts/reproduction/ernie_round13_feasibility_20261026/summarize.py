"""Summarize completed measurements and transparent linear cost projections."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/ernie_round13_feasibility_20261026'
BASE=OUT/'remote/runs'
states={s:json.loads((BASE/f'ernie_round13_feasibility_20261026_{s}/checkpoints/measurement.json').read_text(encoding='utf-8')) for s in ['ernie','tabicl']}
rows=[]
for stage,d in states.items():
    for name in sorted({x['name'] for x in d['events']}):
        events=[x for x in d['events'] if x['name']==name]
        cuda=[x['cuda_event_ms'] for x in events if x['cuda_event_ms'] is not None]
        rows.append({'stage':stage,'component':name,'n':len(events),'wall_sum_seconds':sum(x['wall_seconds'] for x in events),'wall_median_seconds':statistics.median(x['wall_seconds'] for x in events),'wall_min_seconds':min(x['wall_seconds'] for x in events),'wall_max_seconds':max(x['wall_seconds'] for x in events),'cpu_sum_seconds':sum(x['cpu_seconds'] for x in events),'cuda_sum_ms':sum(cuda) if cuda else None})
with (OUT/'component_costs.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ev=states['ernie']['events']
cpu=statistics.median(x['wall_seconds'] for x in ev if x['name']=='official_CPU_input_assembly')
projections={}
for label in ['B_PT','B_RND']:
    parts={n:[x['wall_seconds'] for x in ev if x['name']==label+'_'+n] for n in ['forward','input_assembly','readout']}
    per=[cpu+sum(parts[n][i] for n in parts) for i in range(6)]
    warm=per[1:] if label=='B_PT' else per
    overhead=sum(x['wall_seconds'] for x in ev if x['name'] in ([label+'_device_setup','checkpoint_load_and_official_build'] if label=='B_PT' else [label+'_device_setup','full_random_initialization']))
    cold_first_extra=max(0,per[0]-statistics.median(warm)) if label=='B_PT' else 0
    projections[label]={'basis':'four homogeneous design-site synthetic sequences; batch=1 FP32; first PT call separately charged; includes certificate readout I/O; no population interval','warm_seconds_per_sequence_median':statistics.median(warm),'warm_observed_min_seconds':min(warm),'warm_observed_max_seconds':max(warm),'one_time_load_or_init_and_transfer_seconds':overhead,'first_forward_extra_seconds':cold_first_extra,'2004_sequences_point_seconds':overhead+cold_first_extra+2004*statistics.median(warm),'2004_sequences_observed_range_scaling_seconds':[overhead+cold_first_extra+2004*min(warm),overhead+cold_first_extra+2004*max(warm)],'401_new_sequences_feature_seconds':401*statistics.median(warm),'single_new_sequence_feature_seconds':statistics.median(warm),'excludes_process_import_and_inter_environment_restart':True}
summary={'status':'COMPLETE_BOUNDED_TECHNICAL_FEASIBILITY','scientific_effect':'NOT_EVALUATED','round12_state':'CLOSED_FAILED_IMPLEMENTATION','task_start_utc':'2026-10-26T02:46:09Z','gpu_phase_seconds':sum(x['gpu_phase_seconds'] for x in states.values()),'gpu_phase_limit_seconds':900,'attempts':{s:x['attempts'] for s,x in states.items()},'completed':{s:x['completed'] for s,x in states.items()},'failed_model_calls':0,'unexecuted_authorized_model_calls':0,'additional_model_calls_permitted':False,'independent_array_review':'independent_array_review.json','component_costs':'component_costs.csv','projections':projections,'full_table_features_extracted':False,'real_gbsa_scores_computed':False,'MLI_model_calls':0,'model_processes_remaining':0,'environment_asset_preparation_cpu_seconds':None,'workstation_download_wall_seconds_rounded':72,'workstation_download_basis':'curl progress elapsed rounded to whole seconds','weight_upload_seconds':None,'fresh_single_query_TabICL_seconds':None,'cross_environment_end_to_end_seconds':None,'missing_measurements_not_zero_filled':True}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
proposal={'status':'DRAFT_RESOURCE_PROPOSAL_NOT_AUTHORIZED','scope':'B-related part of original design only; A remains unmeasured; no scientific candidate/seed/gate changes','gpu_processes_max':1,'CPU_workers_max':2,'gpu_memory_reservation_gib':8,'host_memory_reservation_gib':16,'encoder_phase_wall_seconds_cap_proposed':600,'B_related_model_phase_wall_seconds_cap_proposed':3600,'complete_B_related_execution_wall_seconds_cap_proposed':14400,'B_inputs_including_original_timing_and_audit_proposal':6426,'B_related_TabICL_contexts_including_audit':264,'B_related_TabICL_predict_calls_including_timing_and_audit':288,'B_related_logical_view_calls':2304,'reference_tree_fits_unchanged':180,'encoder_projection_minutes_engineering_allowance':[3,6],'TabICL_projection_minutes_engineering_allowance':[12,25],'tree_and_complete_single_candidate_query_cost':'not newly measured in this bounded task','scientific_cost_gate_caps_unchanged':{'cold_ratio_cap':None,'warm_single_cap_seconds':None,'warm401_cap_seconds':None},'formal_run_authorized':False}
(OUT/'formal_resource_proposal.json').write_text(json.dumps(proposal,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'status':summary['status'],'gpu_seconds':summary['gpu_phase_seconds'],'projections':projections},indent=2))
