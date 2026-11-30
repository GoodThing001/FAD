"""Saved-record cost reconstruction; no scientific runtime imports or calls."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,math,shutil,sqlite3
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
TAG='rna_round16_cost_revision1_20261027'
OUT=ROOT/'reports'/TAG
SOURCE=ROOT/'evidence/rna_round16_24h_r1_20261027/delivery_20261027'
BASE=SOURCE/'reports/rna_round16_24h_r1_20261027'
PLAN=SOURCE/'configs/experiments/rna_round16_24h_r1_20261027/formal_plan_active.json'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def relative(path):return Path(path).relative_to(ROOT).as_posix()
def finite(value):return isinstance(value,(int,float)) and math.isfinite(value)


def build():
    OUT.mkdir(parents=True,exist_ok=False);(OUT/'unchanged_performance').mkdir()
    plan=read(PLAN);group=read(BASE/'groups.json');phases={int(s):phase for phase,key in [('random','random_seeds'),('group','group_seeds')] for s in plan[key]}
    assert len(phases)==60 and len(group['minimum_groups'])==52
    original=read(BASE/'stage_decision.json');cost=pd.read_csv(BASE/'cost/cold_cost_per_seed.csv',float_precision='round_trip')
    mapping=[];splits=[];search=[];physical=[];reuse=[];native=[];fixed_counts={}
    for seed,phase in phases.items():
        folder=BASE/'development/seeds'/str(seed);choice=read(folder/'feature_selection.json');outer=read(folder/'split.json')
        dbfile=folder/'predictions.sqlite';db=sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)
        data=db.execute('SELECT unit,stage,recipe,state,train,test,cost,inherited_from FROM units').fetchall();byunit={r[0]:r for r in data}
        assert 'AF' not in byunit
        expected={f'INNER_{fold}_{g}' for fold in range(2) for g in ['P',*group['minimum_groups']]}
        assert {r[0] for r in data if r[1]=='inner'}==expected
        times=[];cpu=[];cuda=[]
        for fold in range(2):
            inside=choice['inner_splits'][fold];tr=inside['train'];te=inside['test'];assert not set(tr)&set(te) and set(tr)|set(te)==set(outer['train'])
            split_id=f'{seed}:inner{fold}';splits.append({'split_id':split_id,'seed':seed,'phase':phase,'fold':fold,'train':tr,'validation':te,'source':relative(folder/'feature_selection.json')})
            for g in ['P',*sorted(group['minimum_groups'])]:
                unit=f'INNER_{fold}_{g}';r=byunit[unit];c=json.loads(r[6]);assert r[3]=='COMPLETE'
                assert json.loads(r[4])==tr and json.loads(r[5])==te
                assert finite(c.get('context_seconds')) and finite(c.get('prediction_seconds')) and c['views']==8
                seconds=c['context_seconds']+c['prediction_seconds'];times.append(seconds)
                cpu.append(c.get('cpu_seconds'));cuda.append(c.get('CUDA_ms'))
                mapping.append({'seed':seed,'phase':phase,'fold':fold,'group':g,'unit':unit,'split_id':split_id,
                  'training_rows':len(tr),'validation_rows':len(te),'state':r[3],'physical_event_id':f'r16:{seed}:{unit}',
                  'context_seconds':c['context_seconds'],'predict_seconds':c['prediction_seconds'],'known_serial_component_seconds':seconds,
                  'CPU_seconds':c.get('cpu_seconds'),'CUDA_predict_ms':c.get('CUDA_ms'),'views':c['views'],
                  'full_unit_seconds':None,'unmeasured_part':'caller feature slicing, bookkeeping, logging and selection logic',
                  'source_database':relative(dbfile),'source_table':'units','source_primary_key':unit})
        search.append({'seed':seed,'phase':phase,'expected_units':106,'mapped_units':len(times),
          'context_seconds':sum(byunit[u][3]=='COMPLETE' and json.loads(byunit[u][6])['context_seconds'] for u in expected),
          'predict_seconds':sum(json.loads(byunit[u][6])['prediction_seconds'] for u in expected),
          'known_search_model_seconds':sum(times),'full_search_seconds':None,
          'CPU_seconds':sum(cpu) if all(finite(v) for v in cpu) else None,
          'CUDA_predict_ms':sum(cuda) if all(finite(v) for v in cuda) else None,
          'new_contexts':106,'new_predictions':106,'views':848,'missing_timing_count':sum(not finite(v) for v in cpu),
          'search_bookkeeping_seconds':None,'all_candidate_cold_feature_seconds':None})
        ledger=read(folder/'call_ledger.json')
        for k in ['contexts_attempted','contexts_completed','predicts_attempted','predicts_completed','views_charged','views_completed']:
            fixed_counts[k]=fixed_counts.get(k,0)+ledger[k]
        for r in data:
            unit,stage,recipe,state,train,test,serialized,parent=r;c=json.loads(serialized)
            if state.startswith('INHERITED_'):
                source=parent;contribution=0.;reason='no new model call; exact-input or exact-recipe reuse'
                if unit=='TF':
                    assert choice['selected_columns']==group['P_columns'];assert train==byunit['T0'][4] and test==byunit['T0'][5]
                    source='T0'
                reuse.append({'seed':seed,'phase':phase,'unit':unit,'physical_source_unit':source,'known_incremental_model_seconds':0.,'raw_context_seconds':c.get('context_seconds'),
                  'raw_predict_seconds':c.get('prediction_seconds'),'known_zero_reason':reason,'independent_deployment_must_include_source_dependency':True})
            else:
                source=unit;reason='observed execution'
                contribution=c.get('native_fit_and_deployment_seconds') if unit=='A0' else c.get('context_seconds',float('nan'))+c.get('prediction_seconds',float('nan'))
                assert finite(contribution)
            prior=seed==171002 and unit=='T0'
            physical.append({'seed':seed,'phase':phase,'unit':unit,'stage':stage,'state':state,'physical_source_unit':source,
              'physical_event_id':f'prior24h:{seed}:{unit}' if prior else f'r16:{seed}:{source}',
              'physical_incremental_model_seconds':contribution,'contribution_type':reason,
              'origin':'accepted prior run' if prior else 'current run','additive_to_driver_wall':False,
              'cost_includes_context_and_predict':True,'CUDA_predict_ms':c.get('CUDA_ms'),'CPU_seconds':c.get('cpu_seconds'),
              'source_database':relative(dbfile)})
        for sub,kind in [(folder/'A0_native','development')]:
            led=read(sub/'call_ledger.json');complete=read(sub/'complete.json')
            native.append({'seed':seed,'phase':phase,'kind':kind,'ledger':led,'wall_seconds':complete['wall_seconds'],'source':relative(sub/'call_ledger.json')})
        db.close()
    assert len(mapping)==6360
    pd.DataFrame(mapping).to_csv(OUT/'TF_omitted_inner_units.csv',index=False)
    write(OUT/'TF_inner_split_records.json',splits)
    pd.DataFrame(search).to_csv(OUT/'search_cost_by_seed.csv',index=False)
    pd.DataFrame(physical).to_csv(OUT/'batch_physical_unit_accounting.csv',index=False)
    pd.DataFrame(reuse).to_csv(OUT/'cache_reuse_accounting.csv',index=False)
    lookup={r['seed']:r for r in search};corrected=[]
    for c in cost.to_dict('records'):
        seed=int(c['seed']);arm=c['arm'];s=lookup[seed];base=c['matched_T0_cold_seconds']
        row=dict(c);row.update(prior_reported_cold_seconds=c['cold_total_seconds'],prior_reported_ratio=c['cold_ratio_to_T0'],
          numeric_cost_basis='sum of saved measured components, not a directly timed independent cold run',
          hardware='5090 Linux; shared NUPACK CPU components',standalone_selection_searches=1 if arm=='TF' else 0)
        if arm=='TF':
            row.update(cold_total_seconds=None,cold_ratio_to_T0=None,full_cold_cost_determined=False,
              prior_cost_scope='INCOMPLETE_SCOPE_DO_NOT_USE_FOR_DECISIONS',
              known_cold_cost_lower_bound_seconds=c['cold_total_seconds']+s['known_search_model_seconds'],
              cold_ratio_known_lower_bound=(c['cold_total_seconds']+s['known_search_model_seconds'])/base,
              omitted_inner_context_seconds=s['context_seconds'],omitted_inner_predict_seconds=s['predict_seconds'],
              inner_units_included=106,full_search_seconds=None,all_search_feature_cold_seconds=None,
              dependency_scope='original measured cold components plus106 disjoint inner context/predict intervals; remaining full-search feature and bookkeeping costs unknown; no overlapping feature timers added',
              cold_gate_pass=False,cold_gate_basis='known per-seed lower-bound ratios have median above50')
        else:
            row.update(full_cold_cost_determined=True,prior_cost_scope='UNCHANGED_COMPONENT_SCOPE_NO_FSEL_DEPENDENCY',
              known_cold_cost_lower_bound_seconds=None,cold_ratio_known_lower_bound=None,
              omitted_inner_context_seconds=None,omitted_inner_predict_seconds=None,inner_units_included=0,
              full_search_seconds=None,all_search_feature_cold_seconds=None,
              dependency_scope='no FSEL dependency; original measured component sum retained',cold_gate_pass=True,cold_gate_basis='unchanged component-cost definition')
        corrected.append(row)
    pd.DataFrame(corrected).to_csv(OUT/'cold_cost_per_seed.csv',index=False)
    cached=[]
    for seed,phase in phases.items():
        folder=BASE/'development/seeds'/str(seed);db=sqlite3.connect((folder/'predictions.sqlite').as_uri()+'?mode=ro',uri=True)
        for arm in ['T0','TF','A0']:
            row=db.execute('SELECT state,cost FROM units WHERE unit=?',(arm,)).fetchone();c=json.loads(row[1]);source=arm
            if arm=='TF' and row[0]=='INHERITED_IDENTICAL_PIPELINE':source='T0';c=json.loads(db.execute("SELECT cost FROM units WHERE unit='T0'").fetchone()[0])
            model=c['native_fit_and_deployment_seconds'] if arm=='A0' else c['context_seconds']+c['prediction_seconds']
            known=model+lookup[seed]['known_search_model_seconds'] if arm=='TF' else model
            cached.append({'seed':seed,'phase':phase,'arm':arm,'cache_scenario':'all numeric features and generic runtime resident; new training split still performs its search',
              'known_model_cost_lower_bound_seconds':known,'full_cached_workflow_seconds':None,
              'missing_part':'cache slicing, decision bookkeeping and persistence; no new timing measured',
              'final_model_cost_source_unit':source,'search_units_required':106 if arm=='TF' else 0,
              'not_equivalent_to_already_selected_fitted_state_inference':True})
        db.close()
    pd.DataFrame(cached).to_csv(OUT/'cached_workflow_lower_bounds.csv',index=False)
    for name in ['paired_summary.csv','paired_per_seed.csv','all_group_spearman_results.csv','group_increment_summary.csv','group_increment_per_seed.csv','mean_metrics.csv','three_arm_per_seed.csv','selection_frequency.csv','distance_summary.csv','distance_per_seed.csv']:
        shutil.copyfile(BASE/name,OUT/'unchanged_performance'/name)
    shutil.copyfile(BASE/'cost/end_to_end.csv',OUT/'end_to_end.csv')
    for name in ['group_spearman_forest.png','group_spearman_forest.pdf','workflow_paired_spearman.png']:
        shutil.copyfile(BASE/name,OUT/'unchanged_performance'/name)
    table=pd.DataFrame(corrected);tf=table[table.arm=='TF'];median_lower=float(tf.cold_ratio_known_lower_bound.median())
    revised=json.loads(json.dumps(original));revised.update(status='CLOSED_NO_PROMOTION_WITH_COST_LOWER_BOUND',closed=True,
      reduced_scope_complete=False,development_outputs_and_predeclared_replays_complete=True,cost_record_revision_complete=True,
      full_TF_cost_determined=False,original_full_column_scope_complete=False,additional_model_calls=0,
      source_completion_gate_superseded_for_cost_acceptance=True,original_artifacts_preserved=True)
    d=revised['candidate_decisions']['TF'];d['prior_reported_cold_ratio_median_incomplete_scope']=d['cold_ratio_median'];d['cold_ratio_median']=None
    d['cold_ratio_median_known_lower_bound']=median_lower;d['criteria_pass']['cold_cost']=False;d['full_cold_cost_determined']=False
    d['cold_gate_reason']='median of saved per-seed lower-bound ratios already exceeds50; full ratio remains unknown'
    for arm,value in revised['candidate_decisions'].items():
        scientific={k:v for k,v in value['criteria_pass'].items() if k not in ['cold_cost','E2E_one','E2E_401','integrity']}
        value['performance_benefit_pass']=all(v is True for v in scientific.values())
        value['cost_criteria_pass']=all(value['criteria_pass'][k] is True for k in ['cold_cost','E2E_one','E2E_401'])
        value['composite_promotion_pass']=value['performance_benefit_pass'] and value['cost_criteria_pass'] and value['criteria_pass']['integrity']
        value['effective_development_gain']=False;value['confirmation_eligible']=False;value['confirmation_started']=False
    write(OUT/'stage_decision.json',revised)
    write(OUT/'missing_timing_register.json',{'TF':{'full_cold_cost_seconds':None,'final_median_ratio':None,
      'known_lower_bound_median_ratio':median_lower,'remaining_missing':['complete cold generation of every candidate group used in FSEL, as a non-overlapping workflow component','feature matrix slicing, logging, search selection and persistence overhead not individually timed'],
      'old_24_1785_scope':'incomplete, not an acceptance result','not_added_as_new_disjoint_time':['37.573476s upstream feature assembly and selected feature construction may overlap; neither is added twice to the lower bound']},
      'AF':{'status':'NOT_RUN_RESOURCE_ADMISSION_FAILED','formal_outputs':0,'cold_cost_seconds':None,'cold_ratio':None,'cost_gate_pass':None,
       'conditional_dependency':'same106-search-unit FSEL once per independent AF workflow; co-run TF/AF would share one physical FSEL execution',
       'technical_max_AF_is_not_formal_AF':True},'all_unknowns_retained_as_null':True})
    pd.DataFrame([
      {'workflow':'T0','FSEL_required':False,'formal_outputs':60,'cost_effect':'no omitted FSEL dependency','cost_status':'UNCHANGED'},
      {'workflow':'TF','FSEL_required':True,'formal_outputs':60,'cost_effect':'106 omitted measured inner units per seed; full-search representation and overhead incomplete','cost_status':'LOWER_BOUND_FAIL'},
      {'workflow':'A0','FSEL_required':False,'formal_outputs':60,'cost_effect':'no omitted FSEL dependency; native training and full-D deployment already included','cost_status':'UNCHANGED'},
      {'workflow':'AF','FSEL_required':True,'formal_outputs':0,'cost_effect':'same dependency would apply, but no formal AF cost was measured or claimed','cost_status':'NOT_RUN_NOT_A_NEGATIVE_RESULT'}
    ]).to_csv(OUT/'workflow_dependency_review.csv',index=False)
    metrics=[]
    for phase,part in tf.groupby('phase'):
        metrics.append({'phase':phase,'seeds':len(part),'prior_median_ratio_incomplete':float(part.prior_reported_ratio.median()),'corrected_full_median_ratio':None,'median_known_ratio_lower_bound':float(part.cold_ratio_known_lower_bound.median()),'median_omitted_search_seconds':float(pd.DataFrame(search).query('phase==@phase').known_search_model_seconds.median()),'gate_pass':False})
    metrics.append({'phase':'all60','seeds':60,'prior_median_ratio_incomplete':float(tf.prior_reported_ratio.median()),'corrected_full_median_ratio':None,'median_known_ratio_lower_bound':median_lower,'median_omitted_search_seconds':float(pd.DataFrame(search).known_search_model_seconds.median()),'gate_pass':False})
    pd.DataFrame(metrics).to_csv(OUT/'cost_summary.csv',index=False)
    # Physical stage observations are separate from standalone deployment charges.
    fixed=read(BASE/'development/fixed_matrix_completion.json');rep=read(BASE/'post_resources/independent_replays.json');post=read(BASE/'post_resources/cold_and_E2E_cost.json')
    raw=read(ROOT/'reports/rna_feature_adaptation_round16_20261027/raw_structure_complete.json');assembly=read(ROOT/'reports/rna_feature_adaptation_round16_20261027/feature_assembly.json');asset=read(BASE/'cost/cold_structure_asset/complete.json')
    batch=[
      {'stage':'raw full-fold preparation','hardware':'CPU;2workers one thread each','wall_seconds':raw['wall_seconds'],'process_wall_seconds_sum':None,'CPU_seconds':None,'included_in_stage':'separate upstream stage; charge physical execution once'},
      {'stage':'upstream full feature assembly','hardware':'CPU','wall_seconds':assembly['wall_seconds'],'process_wall_seconds_sum':None,'CPU_seconds':None,'included_in_stage':'upstream construction; not a substitute for independently measured full FSEL cold dependency'},
      {'stage':'main two-GPU matrix','hardware':'2xRTX5090','wall_seconds':fixed['wall_seconds'],'process_wall_seconds_sum':fixed['model_process_wall_seconds'],'CPU_seconds':None,'included_in_stage':'all main fixed cells,FSEL and60native fits; do not add inner-unit costs again to this wall'},
      {'stage':'predeclared independent replays','hardware':'RTX5090','wall_seconds':rep['wall_seconds'],'process_wall_seconds_sum':None,'CPU_seconds':rep['full_child_CPU_seconds'],'included_in_stage':'24fixed,6zero and6native repeats; not part of candidate deployment cost'},
      {'stage':'post cost measurement','hardware':'CPU+RTX5090 endpoints','wall_seconds':post['wall_seconds'],'process_wall_seconds_sum':None,'CPU_seconds':post['full_child_CPU_seconds'],'included_in_stage':'includes local/ref asset,all selected assembly and18E2E cases; do not add components again'},
      {'stage':'post local/ref structure asset component','hardware':'CPU one worker','wall_seconds':asset['wall_seconds'],'process_wall_seconds_sum':None,'CPU_seconds':None,'included_in_stage':'already inside post cost measurement; do not add again'}]
    pd.DataFrame(batch).to_csv(OUT/'batch_stage_costs.csv',index=False)
    physical_frame=pd.DataFrame(physical);folds=physical_frame[physical_frame.stage=='inner']
    assert len(folds)==6360 and not folds.physical_event_id.duplicated().any()
    ownership={'FSEL_physical_executions':60,'inner_units_once_per_batch':6360,'known_inner_component_seconds_sum':float(folds.physical_incremental_model_seconds.sum()),
      'sum_kind':'sum of unit process wall components, not elapsed batch wall; two GPU timelines overlap',
      'hypothetical_AF_extra_FSEL_execution_if_sharing_TF':0,'AF_executed':False,'independent_AF_deployment_would_charge_FSEL_once':True,
      'TF_no_selected_groups_still_pays_completed_search':True,'cache_reuse_zero_is_structural_not_missing_timing_imputation':True}
    write(OUT/'shared_computation_ownership.json',ownership)
    # Retain the original counter semantics, including interrupted attempts.
    inherited=read(BASE/'inherited_attempts.json');prior={}
    for item in inherited['seed_ledgers']:
        for k in ['contexts_attempted','contexts_completed','predicts_attempted','predicts_completed','views_charged','views_completed']:prior[k]=prior.get(k,0)+item[k]
    replay=read(BASE/'post_replay/call_ledger.json')
    for seed in plan['audit_seeds']:
        folder=BASE/'post_replay'/f'{seed}_A0_repeat';led=read(folder/'call_ledger.json');complete=read(folder/'complete.json')
        native.append({'seed':seed,'phase':phases[seed],'kind':'independent_replay','ledger':led,'wall_seconds':complete['wall_seconds'],'source':relative(folder/'call_ledger.json')})
    native_totals={'attempts':{},'completed':{}}
    for record in native:
        for kind in native_totals:
            for key,value in record['ledger'][kind].items():native_totals[kind][key]=native_totals[kind].get(key,0)+value
    write(OUT/'native_ledger_sources.json',native)
    cumulative={'current_main_fixed':fixed_counts,'inherited_previous_attempts':prior,'previous_accepted_prediction_views':inherited['previously_accepted_prediction_views'],
      'previous_known_physically_completed_views_including_unaccepted':inherited['known_model_completed_views_in_previous_run'],
      'accepted_prior_T0_record_is_counted_once':True,'predeclared_fixed_and_zero_replay':replay,'native_total_60plus6':native_totals,
      'E2E_original_ledger':read(BASE/'cost/call_ledger.json'),'round16_technical_history':read(ROOT/'reports/rna_feature_adaptation_round16_20261027/call_ledger.json'),
      'round15_history_unchanged':read(ROOT/'reports/tabicl_finetune_round15_feasibility_recovery2_20261026/closeout.json'),
      'new_training_contexts':0,'new_predictions':0,'new_feature_extractions':0,'budget_reset':False,'counter_semantics':'attempt/reserved/accepted/known-completed preserved separately; do not add accepted predictions again to their parent attempt ledger'}
    write(OUT/'cumulative_call_ledger_preserved.json',cumulative)
    manifest=read(SOURCE/'runs/rna_round16_24h_r1_20261027_execution/run_manifest.json');ending=read(SOURCE/'runs/rna_round16_24h_r1_20261027_execution/FAILED')
    tz=ZoneInfo('Asia/Shanghai');begin=datetime.fromisoformat(manifest['created_at']).replace(tzinfo=tz);end=datetime.fromisoformat(ending['completed_at']).replace(tzinfo=tz)
    write(OUT/'observed_batch_wall.json',{'hardware':'5090 Linux batch only','runner_start_BJT':begin.isoformat(),'runner_end_BJT':end.isoformat(),'elapsed_wall_seconds':(end-begin).total_seconds(),
      'summed_main_GPU_process_wall_seconds':fixed['model_process_wall_seconds'],'never_substitute_process_sum_for_elapsed_wall':True,
      'original_runner_marker':'FAILED return_code4 retained for original full-scope wrapper','new_scientific_model_failure':False,'full_cost_acceptance_superseded_by_revision':True})
    other_root=ROOT/'reports/rna_round16_columns_3080_20261027';snap=sorted((ROOT/'reports/fmn_round16_monitor_20261027').glob('3080_*.json'),key=lambda p:p.stat().st_mtime)[-1];other=read(snap)
    write(OUT/'other_hardware_costs.json',{'status':'3080_BACKGROUND_STILL_RUNNING_SNAPSHOT_ONLY','source_snapshot':relative(snap),'snapshot_unix':other['sample_unix'],
      'resource_snapshot':other['progress']['resources.json'],'progress_at_snapshot':{k:v for k,v in other['progress'].items() if k.startswith('worker')},
      'technical_decision':read(other_root/'technical/decision.json'),'technical_host_peak_original_invalid_not_used':True,
      'full_process_host_technical_peak':None,'recording_review':read(other_root/'recording1/admission.json'),
      'no_FSEL_in_scalar_matrix':True,'5090_costs_not_transferred_to3080':True,'costs_not_pooled_across_hardware':True})
    missing=[{'component':'TF full independent cold cost','value':None,'reason':'full candidate feature dependency and search overhead lack complete non-overlapping timing'},
      {'component':'TF feature-cache resident full cost','value':None,'reason':'recorded model components available; cache access and search bookkeeping incomplete'},
      {'component':'AF formal cost','value':None,'reason':'not admitted or executed'},
      {'component':'main phase full-process CPU time','value':None,'reason':'main driver records process wall and per-unit CPU but not complete process-lifecycle CPU'},
      {'component':'technical3080 full process-tree host peak','value':None,'reason':'initial sampler only observed venv redirector parents; cannot recover after exit'}]
    write(OUT/'missing_costs.json',missing)
    write(OUT/'revision_manifest.json',{'status':'SAVED_RECORD_COST_CORRECTION','source_bundle':relative(SOURCE),'source_plan':relative(PLAN),'output':relative(OUT),
      'mapped_search_units':len(mapping),'seeds':60,'additional_model_calls':0,'new_feature_extractions':0,'new_timing_experiments':0,
      'original_predictions_and_metrics_modified':False,'monitor_settings_modified':False,'original24_18_scope':'INCOMPLETE_COST_SCOPE_NOT_USED_FOR_DECISIONS',
      'full_TF_ratio_determined':False,'TF_median_known_ratio_lower_bound':median_lower,'closure_status':revised['status']})
    print(json.dumps({'output':relative(OUT),'mapped_units':len(mapping),'median_lower_bound':median_lower,'native_totals':native_totals},ensure_ascii=False))


if __name__=='__main__':build()
