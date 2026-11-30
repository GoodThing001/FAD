"""Freeze the authorized pool matrix before any model scoring."""
import csv,hashlib,json,re
from .common import ROOT,CFG,OUT,TAG,write

def main():
    assert not (CFG/'frozen_plan.json').exists()
    conflicts=[];scanned=0
    for folder in [ROOT/'configs/experiments',ROOT/'reports']:
        for path in folder.rglob('*.json'):
            if TAG in str(path) or path.stat().st_size>400000:continue
            if folder.name=='reports' and not any(k in path.name.lower() for k in ['seed','frozen','plan','decision','manifest','authorization']):continue
            text=path.read_text(encoding='utf-8-sig',errors='replace');scanned+=1
            if re.search(r'(?<![\d.])1700(?:0[1-9]|[12]\d|30)(?![\d.])',text):conflicts.append(str(path.relative_to(ROOT)))
    assert not conflicts,conflicts
    active=json.loads((ROOT/'data/active_dataset.json').read_text())
    registry=list(csv.DictReader((ROOT/'data/registry.csv').open(encoding='utf-8-sig')))
    row=next(v for v in registry if v['dataset_id']==active['dataset_id'])
    assert active['dataset_id']=='fad_latest_20261021' and row['source_path']==active['path'] and row['sha256']==active['sha256']
    assert hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()==active['sha256']
    prior=json.loads((ROOT/'configs/experiments/tabicl_label_coverage_20261027/frozen_plan.json').read_text())
    p={k:prior[k] for k in ['source_path','source_commit','weight_path','weight_sha256','inference_kwargs','numeric_environment']}
    p.update(tag=TAG,status='FROZEN_AUTHORIZED_EXECUTION',dataset_id=active['dataset_id'],data_path=active['path'],data_sha256=active['sha256'],target='gbsa',direction='minimize',positions=[115,116,117,118,119,133,134,135,136,137,138,139],bases='ACGU',seeds=list(range(170001,170031)),precheck_seeds=[170001,170002],holdout=401,initial=200,pool=1403,batches=5,batch_size=20,arms=['R','T','E','L','K'],bootstrap_replicates=10000,bootstrap_seed=2026102817,gpu_wall_seconds=86400,
      resource_caps={'gpu_processes':1,'GPU_index':0,'GPU_process_GiB':28,'host_RSS_GiB':24,'CPU_threads':2,'CPU_train_workers':1},
      call_caps={'ensemble_fits_attempted':3330,'member_fits_attempted':33300,'ensemble_predictions_attempted':3270,'member_predictions_attempted':16350,'tabicl_contexts_attempted':300,'tabicl_predictions_attempted':300,'tabicl_views_charged':2400},
      per_seed_physical_calls={'ensemble_fit_states':111,'KB_temporary_updates':95,'member_fits':555,'member_fit_phases_selection_plus_refit':1110,'ensemble_predictions':109,'member_predictions':545,'TabICL_contexts':10,'TabICL_predicts':10,'TabICL_views':80},
      primary_comparisons=['K_vs_E','K_vs_T'],benefit='comparator_final_discovery_regret - K_final_discovery_regret',confidence=.975,
      gates={'mean_benefit_each_min':.5,'CI_low_each_above':0.,'pool_top10_K_minus_T_min':-.02,'holdout_T_evaluator_spearman_K_minus_T_min':-.01},
      seed_streams={'algorithm':'uint32 SeedSequence([20261028,outer_seed,stream,member])','split_stream':1,'real_validation_stream':2,'random_sampling_stream':3,'member_initialization_stream':10,'member_selection_shuffle_stream':11,'member_refit_shuffle_stream':12,'TabICL_random_state':'seed32(outer_seed,20)'},
      deep_model={'widths':[48,128,64,1],'activation':'ReLU','dropout':0,'parameters':14593,'members':5,'optimizer':'AdamW','lr':.001,'weight_decay':.0001,'betas':[.9,.999],'eps':1e-8,'batch_size':64,'max_epochs':100,'patience':10,'earlystop_min_delta':0,'epoch_ties':'first','target_scaling':'selection real F only; refit all real known; pseudo excluded from statistics; ddof0; constant scale1','validation':'ceil(.2*n_real), label-independent positions; pseudo never validation','refit':'new model same member initialization; all real known plus pseudo for selected epoch'},
      acquisition={'E':'mean','L':'quantile0.10 linear interpolation','K':'quantile0.10; append selected mean temporarily; 19 refits per batch, none after item20','tie':'exact score ascending then candidate_id ascending'},
      shared_computation={'initial_ensemble':'one fit and one P0 prediction shared E/L/K; initial holdout diagnosis once; standalone arm costs include dependency once','T_final_context':'sixth context after batch5 reused for T common holdout evaluation'},
      stops=['precheck 1.25*30*slower_complete_seed_seconds plus startup exceeds86400','model failure or resource cap','GPU cumulative wall86400','systematic data or metric failure'],automatic_confirmation=False,monitor=False)
    write(CFG/'frozen_plan.json',p)
    write(CFG/'seed_reservation_review.json',{'status':'PASS_NO_PRIOR_DEVELOPMENT_SEED_CONFLICT','scanned_json_files':scanned,'conflicts':conflicts,'reserved_seeds':p['seeds'],'scope':'local frozen configs and compact seed/decision records; remote checked before launch'})
    write(CFG/'data_identity_review.json',active)
    write(CFG/'execution.json',{'name':TAG,'dataset_id':active['dataset_id'],'supports_log_dir':True,'entrypoint':'scripts/reproduction/'+TAG+'/launch.py','arguments':{},'acceptance':{'expected_rows':150}})
    print(json.dumps({'frozen_config':str(CFG),'seed_files':scanned,'call_caps':p['call_caps']}))

if __name__=='__main__':main()
