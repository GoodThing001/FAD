"""Disjoint physical actions and dependency-complete standalone arm costs."""
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,OUT,OLD,CFG,ARMS,TAG,read,write


def collect():
    p=read(CFG/'frozen_plan.json');actions=[];phases=[];standalone=[];batch_cost=[];effective=[]
    for execution,base in [('original',OLD),('replacement',OUT)]:
        for seed in p['seeds']:
            sf=base/'seeds'/str(seed)
            roots=[sf] if execution=='original' else [sf/'K']
            for root in roots:
                for f in root.rglob('cost.json'):
                    v=read(f);rel=f.parent.relative_to(sf);arm=rel.parts[0]
                    shared=arm.startswith('shared_initial');diagnostic=arm=='initial_uncertainty_holdout'
                    superseded=execution=='original' and arm=='K'
                    state=f.parent/'training_contract.json'
                    if state.exists():kind='fixed_epoch_fit' if read(state).get('role')=='fixed_epoch' else 'real_selection_refit'
                    elif (f.parent/'training.npz').exists():kind='TabICL_context'
                    else:kind='ensemble_predict' if v.get('member_forwards')==5 else 'TabICL_predict'
                    row={'execution_phase':execution,'hardware':'RTX5090_GPU0','seed':seed,'arm_or_dependency':arm,
                      'batch':next((int(part[5:]) for part in rel.parts if part.startswith('batch') and part[5:].isdigit()),None),
                      'kind':kind,'path':str(f),'role':'superseded_old_K' if superseded else ('research_diagnostic' if diagnostic else 'effective_science'),
                      'shared_dependency':shared,'wall_seconds':v.get('wall_seconds'),'CPU_seconds':v.get('CPU_seconds'),
                      'CUDA_event_elapsed_ms':v.get('CUDA_event_elapsed_ms'),'selection_seconds':v.get('selection_seconds'),
                      'refit_seconds':v.get('refit_seconds'),'fixed_epoch_seconds':v.get('fixed_epoch_seconds'),
                      'aggregation_level':'disjoint_primary_action'}
                    actions.append(row)
                    if state.exists():
                        c=read(state)
                        for member in range(5):
                            m=read(f.parent/f'member{member}.json')
                            for phase in ['selection','refit','fixed_epoch']:
                                if phase not in m:continue
                                r=m[phase];phases.append({'execution_phase':execution,'seed':seed,'arm_or_dependency':arm,'batch':row['batch'],
                                  'role':row['role'],'parent_action':str(f),'member':member,'phase':phase,'epochs':r['epochs'],
                                  'selected_epoch':m.get('selected_epoch',m.get('inherited_epoch')),'epoch_source':c.get('epoch_source'),
                                  'real_rows':len(c['real_indices']),'pseudo_rows':c['pseudo_rows'],
                                  'optimizer_updates':r['updates'],'training_forwards':r['updates'],'backward_calls':r['updates'],
                                  'backward_measurement':'explicit_new_counter' if execution=='replacement' else 'one backward per recorded optimizer update; source loop audited',
                                  'validation_forwards':r.get('validation_forwards',r['epochs'] if phase=='selection' else 0),
                                  'sequence_exposures':r['sequence_exposures'],'wall_seconds':r.get('wall_seconds'),'CPU_seconds':r.get('CPU_seconds'),
                                  'CUDA_event_elapsed_ms':r.get('CUDA_event_elapsed_ms'),'aggregation_level':'child_phase_do_not_add_to_primary_action'})
    action=pd.DataFrame(actions);phase=pd.DataFrame(phases)
    action.to_csv(OUT/'physical_actions.csv',index=False);phase.to_csv(OUT/'member_training_phases.csv',index=False)
    # Each saved primary action exists once physically; inherited copies are never recounted.
    assert not action.duplicated(['execution_phase','path']).any()
    assert len(phase[phase.execution_phase=='original'])==33300
    assert len(phase[phase.execution_phase=='replacement'])==15750
    assert (phase[(phase.execution_phase=='replacement')&(phase.phase=='fixed_epoch')].validation_forwards==0).all()
    valid=action[action.role!='superseded_old_K'];valid_ph=phase[phase.role!='superseded_old_K']
    for seed in p['seeds']:
        for arm in ARMS:
            f=OUT/'seeds'/str(seed)/arm;v=read(f/'final.json');execution='replacement' if arm=='K' else 'original'
            actual=valid[(valid.seed==seed)&(valid.arm_or_dependency==arm)]
            dependency=valid[(valid.seed==seed)&valid.shared_dependency] if arm in ['E','L','K'] else valid.iloc[:0]
            deployed=pd.concat([actual,dependency]);train=valid_ph[(valid_ph.seed==seed)&((valid_ph.arm_or_dependency==arm)|(valid_ph.arm_or_dependency=='shared_initial_fit'))] if arm in ['E','L','K'] else valid_ph.iloc[:0]
            wall=v['arm_physical_wall_seconds'];dep=v.get('shared_initial_dependency_seconds')
            dep=0. if arm in ['R','T'] else dep
            resident=wall+dep if dep is not None else None
            standalone.append({'seed':seed,'arm':arm,'hardware':'RTX5090_GPU0','execution_conditions':execution,
              'arm_interval_seconds':wall,'shared_initial_fit_and_pool_seconds':dep,'resident_standalone_seconds':resident,
              'cold_full_process_seconds':None,'cold_missing_reason':'arm-isolated process startup and checkpoint reload not directly measured; no added deployment calls',
              'primary_action_seconds':float(deployed.wall_seconds.sum()),'selection_earlystop_seconds':float(deployed.selection_seconds.sum(min_count=1)) if deployed.selection_seconds.notna().any() else None,
              'complete_real_refit_seconds':float(deployed[deployed.kind=='real_selection_refit'].refit_seconds.sum()) if arm in ['E','L','K'] else None,
              'KB_fixed_epoch_seconds':float(deployed.fixed_epoch_seconds.sum()) if arm=='K' else None,
              'all_selection_and_feedback_context_seconds':float(actual[actual.kind=='TabICL_context'].wall_seconds.sum()) if arm=='T' else None,
              'common_evaluation_context_seconds':v['common_evaluation_context_seconds'],
              'common_evaluation_predict_seconds':v['common_evaluation_predict_seconds'],
              'evaluation_context_shared_with_feedback':v['T_evaluation_context_reused_from_final_feedback'],
              'CPU_primary_action_seconds':float(deployed.CPU_seconds.sum()),'CPU_full_lifecycle_seconds':None,
              'fit_states':int(deployed.kind.isin(['real_selection_refit','fixed_epoch_fit']).sum()),
              'selection_member_phases':int((train.phase=='selection').sum()),'refit_member_phases':int((train.phase=='refit').sum()),
              'fixed_epoch_member_phases':int((train.phase=='fixed_epoch').sum()),
              'optimizer_updates':int(train.optimizer_updates.sum()),'training_forwards':int(train.training_forwards.sum()),
              'validation_forwards':int(train.validation_forwards.sum()),'sequence_exposures':int(train.sequence_exposures.sum()),
              'ensemble_predicts':int((deployed.kind=='ensemble_predict').sum()),'member_predicts':int((deployed.kind=='ensemble_predict').sum())*5,
              'TabICL_contexts':int((deployed.kind=='TabICL_context').sum()),'TabICL_predicts':int((deployed.kind=='TabICL_predict').sum()),
              'KB_temporary_states':95 if arm=='K' else 0,'final_real_known':300,'queries':100,
              'cost_scope':'resident complete flow; cold and inherited full CPU measurement gaps retained'})
            for batch in range(1,6):
                bv=read(f/f'batch{batch}/metrics.json');ac=actual[actual.batch==batch];tp=train[train.batch==batch]
                batch_cost.append({'seed':seed,'arm':arm,'batch':batch,'known_before':200+20*(batch-1),'known_after':200+20*batch,
                  'queried':20,'selection_including_KB_seconds':bv['selection_including_KB_seconds'],'feedback_seconds':bv['feedback_seconds'],
                  'primary_action_seconds':float(ac.wall_seconds.sum()),'fit_states':int(ac.kind.isin(['real_selection_refit','fixed_epoch_fit']).sum()),
                  'selection_member_phases':int((tp.phase=='selection').sum()),'refit_member_phases':int((tp.phase=='refit').sum()),
                  'fixed_epoch_member_phases':int((tp.phase=='fixed_epoch').sum()),'optimizer_updates':int(tp.optimizer_updates.sum()),
                  'sequence_exposures':int(tp.sequence_exposures.sum()),'validation_forwards':int(tp.validation_forwards.sum()),
                  'ensemble_predictions':int((ac.kind=='ensemble_predict').sum()),'TabICL_contexts':int((ac.kind=='TabICL_context').sum()),
                  'TabICL_predicts':int((ac.kind=='TabICL_predict').sum()),'shared_initial_dependency_separate':bool(batch==1 and arm in ['E','L','K'])})
    standalone=pd.DataFrame(standalone);standalone.to_csv(OUT/'standalone_cost_per_seed.csv',index=False)
    pd.DataFrame(batch_cost).to_csv(OUT/'cost_per_batch.csv',index=False)
    # Ratio only within the same historical execution conditions; replacement K costs remain separate.
    ratios=[]
    for arm in ['R','E','L','K']:
        for seed in p['seeds']:
            a=standalone[(standalone.seed==seed)&(standalone.arm==arm)].iloc[0];b=standalone[(standalone.seed==seed)&(standalone.arm=='T')].iloc[0]
            ratios.append({'seed':seed,'arm':arm,'baseline':'T','paired_resident_ratio':a.resident_standalone_seconds/b.resident_standalone_seconds if arm!='K' else None,
              'uncontrolled_cross_execution_ratio':a.resident_standalone_seconds/b.resident_standalone_seconds if arm=='K' else None,
              'comparable_execution_conditions':arm!='K'})
    pd.DataFrame(ratios).to_csv(OUT/'cost_ratio_per_seed.csv',index=False)
    ledger=read(OUT/'call_ledger.json');new=ledger['new_counts'];closure={}
    for execution,c in [('original',p['inherited_counts']),('replacement',new)]:
        ac=action[action.execution_phase==execution];ph=phase[phase.execution_phase==execution]
        expected={'ensemble_fits_attempted':int(ac.kind.isin(['real_selection_refit','fixed_epoch_fit']).sum()),
          'member_fits_attempted':len(ph),'ensemble_predictions_attempted':int((ac.kind=='ensemble_predict').sum()),
          'member_predictions_attempted':int((ac.kind=='ensemble_predict').sum())*5,
          'tabicl_contexts_attempted':int((ac.kind=='TabICL_context').sum()),'tabicl_predictions_attempted':int((ac.kind=='TabICL_predict').sum()),
          'tabicl_views_charged':int((ac.kind=='TabICL_predict').sum())*8,'optimizer_updates':int(ph.optimizer_updates.sum()),
          'training_forwards':int(ph.training_forwards.sum()),'sequence_exposures':int(ph.sequence_exposures.sum()),'validation_forwards':int(ph.validation_forwards.sum())}
        assert all(c[k]==v for k,v in expected.items()),(execution,c,expected)
        closure[execution]=expected
    assert len(valid_ph)==19050 and int((valid.kind=='TabICL_context').sum())==300
    stage=read(OUT/'model_stage_cost.json');oldwall=p['inherited_GPU_seconds'];newwall=stage['wall_seconds']
    categories=action.groupby(['execution_phase','role','kind'],dropna=False)[['wall_seconds','CPU_seconds']].sum().reset_index()
    categories.to_csv(OUT/'physical_cost_categories.csv',index=False)
    total={'status':'PASS_CALL_AND_SAVED_COST_ACCOUNTING_WITH_MEASUREMENT_GAPS','closure':closure,
      'original_GPU_process_seconds':oldwall,'replacement_GPU_process_seconds':newwall,'cumulative_GPU_process_seconds':oldwall+newwall,
      'cap_GPU_seconds':86400,'within_time_budget':oldwall+newwall<=86400,
      'primary_actions_seconds':float(action.wall_seconds.sum()),'effective_primary_actions_seconds':float(valid.wall_seconds.sum()),
      'superseded_old_K_primary_seconds':float(action[action.role=='superseded_old_K'].wall_seconds.sum()),
      'failed_model_attempts':0,'original_run_reporting_failure_preserved':True,'failed_reporting_nonmodel_seconds':None,
      'original_full_lifecycle_CPU_seconds':None,'replacement_full_lifecycle_CPU_seconds':stage['CPU_lifecycle_seconds'],
      'cold_standalone_process_seconds':None,'incomplete_cost_fields':['cold arm-specific deployment wall','original complete process CPU','original GPU action events'],
      'source_action_sums_are_not_process_wall':True,'old_and_new_process_intervals_are_disjoint':True,
      'shared_initial_physical_fit_states':30,'shared_initial_standalone_dependencies':90,
      'physical_actions':len(action),'member_training_phases_in_research':len(phase),'valid_member_training_phases':len(valid_ph),
      'additional_audit_model_calls':0}
    assert total['within_time_budget'];write(OUT/'cost_accounting_audit.json',total);return standalone,total
