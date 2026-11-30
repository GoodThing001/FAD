"""Freeze valid matrix, exactly missing replacements and old actual consumption."""
from pathlib import Path
import json,csv,hashlib,copy
import numpy as np
import pandas as pd
from scripts.reproduction.bo_pool_refresh_20261028.common import split,seed32

ROOT=Path(__file__).resolve().parents[3];TAG='bo_pool_kb_fixed_20261028';CFG=ROOT/'configs/experiments'/TAG;OUT=ROOT/'reports'/TAG
SOURCE=ROOT/'evidence/bo_pool_refresh_20261028/remote_archive_delivery_20261028/reports/bo_pool_refresh_20261028'

def write(path,v):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    assert not (CFG/'frozen_plan.json').exists()
    old=json.loads((ROOT/'configs/experiments/bo_pool_refresh_20261028/frozen_plan.json').read_text(encoding='utf-8'))
    complete=json.loads((SOURCE/'model_COMPLETE.json').read_text(encoding='utf-8'));counts=complete['ledger']
    stage=json.loads((SOURCE/'model_stage_cost.json').read_text(encoding='utf-8'));prior_seconds=stage['wall_seconds']
    assert json.loads((SOURCE/'independent_array_audit.json').read_text(encoding='utf-8'))['status']=='PASS_COMPLETE_SAVED_ARRAYS'
    active=json.loads((ROOT/'data/active_dataset.json').read_text(encoding='utf-8'));reference=json.loads((ROOT/'data/latest_20261021/reference.json').read_text(encoding='utf-8'))
    registry=list(csv.DictReader((ROOT/'data/registry.csv').open(encoding='utf-8-sig')))
    registered=next(v for v in registry if v['dataset_id']==active['dataset_id'])
    assert active['dataset_id']==old['dataset_id']=='fad_latest_20261021' and registered['source_path']==active['path']==old['data_path']
    assert registered['sha256']==active['sha256']==old['data_sha256'] and hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()==active['sha256']
    assert reference['mutation_positions_1based']==old['positions']
    frame=pd.read_csv(ROOT/active['path']);assert len(frame)==2004 and frame.Sequence.is_unique and frame.Sequence.str.len().eq(149).all()
    reuse=[];missing=[]
    for seed in old['seeds']:
        base=SOURCE/'seeds'/str(seed);s=json.loads((base/'split.json').read_text(encoding='utf-8'));initial,pool,hold=split(2004,seed)
        assert s['initial']==initial.tolist() and s['P0']==pool.tolist() and s['holdout']==hold.tolist()
        assert s['TabICL_uint32']==seed32(seed,20) and s['validation_uint32']==seed32(seed,2)
        for arm in ['R','T','E','L']:
            final=json.loads((base/arm/'final.json').read_text(encoding='utf-8'));z=np.load(base/arm/'final_holdout/evaluation.npz')
            assert np.array_equal(z['truth'],frame.gbsa.to_numpy()[hold]) and np.array_equal(z['indices'],hold)
            reuse.append({'seed':seed,'role':'unchanged_arm','unit':arm,'source':f'reports/bo_pool_refresh_20261028/seeds/{seed}/{arm}',
              'final_outputs':1,'batch_outputs':5,'new_model_calls':0,'source_audit':'PASS_SAVED_SEED_ARRAYS'})
        for kind in ['shared_initial_fit','shared_initial_pool','initial_uncertainty_holdout']:
            reuse.append({'seed':seed,'role':'shared_initial','unit':kind,'source':f'reports/bo_pool_refresh_20261028/seeds/{seed}/{kind}',
              'final_outputs':0,'batch_outputs':0,'new_model_calls':0,'source_audit':'PASS_SAVED_SEED_ARRAYS'})
        for contract in [base/'shared_initial_fit/training_contract.json']+[base/a/f'batch{b}/returned_fit/training_contract.json' for a in ['E','L'] for b in range(1,6)]:
            v=json.loads(contract.read_text(encoding='utf-8'));assert v['pseudo_rows']==0
            for member in range(5):
                row=json.loads(contract.with_name(f'member{member}.json').read_text(encoding='utf-8'))
                assert row['initial_seed']==seed32(seed,10,member) and row['selected_epoch']==int(np.argmin(row['validation_MSE']))+1
                assert row['refit']['epochs']==row['selected_epoch']
        for batch in range(1,6):
            missing.append({'seed':seed,'arm':'K','batch':batch,'kind':'real_feedback_fit','states':1,'member_phases':10,'member_states':5})
            missing.append({'seed':seed,'arm':'K','batch':batch,'kind':'fixed_epoch_temporary','states':19,'member_phases':95,'member_states':95})
    # Exact batch-size bounds: real feedback n=220..300; temporary n=D_t+j, j=1..19.
    real_updates=sum(5*100*(int(np.ceil((n-int(np.ceil(.2*n)))/64))+int(np.ceil(n/64))) for n in [220,240,260,280,300])
    temporary_updates=sum(5*100*int(np.ceil((n+j)/64)) for n in [200,220,240,260,280] for j in range(1,20))
    real_exposures=sum(5*100*(n-int(np.ceil(.2*n))+n) for n in [220,240,260,280,300])
    temporary_exposures=sum(5*100*(n+j) for n in [200,220,240,260,280] for j in range(1,20))
    new={'ensemble_fits_attempted':3000,'member_fits_attempted':15750,'ensemble_predictions_attempted':2970,'member_predictions_attempted':14850,
      'tabicl_contexts_attempted':30,'tabicl_predictions_attempted':30,'tabicl_views_charged':240,'KB_temporary_updates_attempted':2850,
      'optimizer_updates':30*(real_updates+temporary_updates),'training_forwards':30*(real_updates+temporary_updates),
      'sequence_exposures':30*(real_exposures+temporary_exposures),'validation_forwards':75000}
    caps={k:counts.get(k,0)+v for k,v in new.items()}
    valid={'ensemble_states':3330,'real_ensemble_states':480,'temporary_ensemble_states':2850,'final_member_states':16650,
      'real_member_training_phases':4800,'fixed_epoch_member_training_phases':14250,'member_training_phases':19050,
      'ensemble_predictions':3270,'member_predictions':16350,'TabICL_contexts':300,'TabICL_predicts':300,'TabICL_views':2400,
      'batch_outputs':750,'final_outputs':150,'virtual_label_returns':15000,'new_true_GBSA':0,
      'optimizer_update_upper':8265000,'training_exposure_upper':466950000,'real_validation_forward_upper':240000,
      'temporary_validation_forwards':0}
    assert real_updates==20500 and temporary_updates==210500 and new['optimizer_updates']==6930000 and new['sequence_exposures']==391350000
    p=copy.deepcopy(old);p.update(tag=TAG,status='FROZEN_AUTHORIZED_KB_FIXED_EPOCH',old_tag=old['tag'],old_source='reports/bo_pool_refresh_20261028',
      inherited_counts=counts,inherited_GPU_seconds=prior_seconds,original_call_caps=old['call_caps'],new_attempt_caps=new,
      cumulative_attempt_caps=caps,valid_matrix_budget=valid,call_caps=caps,
      kb_rule='select member epochs using real F/V once per batch; temporary fits all real D plus pseudo for inherited epochs, no validation; scale fixed real D only',
      reused_arms=['R','T','E','L'],reused_shared_initial=True,reused_old_K_later_states=False,old_K_cost_retained=True,
      valid_reuse_counts={'ensemble_states':330,'member_training_phases':3300,'ensemble_predictions':300,'member_predictions':1500,'TabICL_contexts':270,'TabICL_predicts':270,'TabICL_views':2160},
      resource_caps=old['resource_caps'],automatic_confirmation=False,monitor=False)
    p['deep_model']['refit']='real fit: all real D for selected epochs; KB temporary: all real D plus pseudo for inherited fixed epochs, no validation'
    write(CFG/'frozen_plan.json',p);write(CFG/'valid_matrix_budget.json',valid)
    write(CFG/'inherited_budget.json',{'original_caps':old['call_caps'],'actual_old_counts':counts,'old_GPU_model_seconds':prior_seconds,
      'old_model_ledger_seconds':complete['GPU_wall_seconds'],'old_runner_status':'FAILED_REPORTING_WITH_COMPLETE_NUMERICAL_MATRIX',
      'remaining_GPU_seconds':86400-prior_seconds,'new_attempt_caps':new,'cumulative_attempt_caps':caps,
      'old_K_ensemble_states_not_in_revised_matrix':3000,'old_K_member_phases_not_in_revised_matrix':30000,
      'other_historical_rounds_excluded_from24h_budget':True,'old_full_process_CPU_seconds':None,
      'CPU_missing_scope':'old runtime/seed component CPU available; original full process CPU not recorded'})
    pd.DataFrame(reuse).to_csv(CFG/'reuse_map.csv',index=False);pd.DataFrame(missing).to_csv(CFG/'missing_state_map.csv',index=False)
    write(CFG/'reuse_admission.json',{'status':'PASS_UNCHANGED_ARM_AND_INITIAL_REUSE','reused_arms':120,'reused_shared_initial_states':30,
      'identical_splits':30,'current_data_identity_verified':True,'model_calls':0,'source_audit_reused':True,'old_K_not_reused':True,
      'source_numeric_environment':old['numeric_environment'],'source_Model_stage_cost_seconds':prior_seconds})
    write(CFG/'execution.json',{'name':TAG,'dataset_id':old['dataset_id'],'supports_log_dir':True,'entrypoint':f'scripts/reproduction/{TAG}/launch.py','arguments':{},'acceptance':{'expected_rows':150}})
    print(json.dumps({'remaining_GPU_seconds':86400-prior_seconds,'new_attempts':new,'cumulative_caps':caps}))

if __name__=='__main__':main()
