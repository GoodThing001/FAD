"""Reconstruct delivered trajectories, metrics, intervals and cost closure on CPU."""
from pathlib import Path
import sys,json,time,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));TAG='tabpfn35_vs_tabicl_greedy_20261029';OUT=ROOT/'reports'/TAG;CFG=ROOT/'configs/experiments'/TAG;DEST=ROOT/'evidence'/TAG/'delivery/local_array_review'
assert not (DEST/'COMPLETE.json').exists();DEST.mkdir(parents=True,exist_ok=True);start=time.time();cpu=time.process_time()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
plan=read(CFG/'frozen_plan.json');schedule=read(CFG/'schedule.json');data=pd.read_csv(ROOT/plan['data_path']);truth=data.gbsa.to_numpy(float);ids=data.candidate_id.to_numpy(dtype=str)
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029 import audit
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.common import representations
codes,p12,c12=representations(data.Sequence,plan['positions_1based']);synthetic=np.load(OUT/'synthetic_inputs.npz');original_load=np.load
def load_saved(path,*args,**kwargs):
    path=Path(path)
    if path.name=='prediction.npz' and not path.exists():
        path=OUT/'delivery_predictions'/path.parent.parent.name/(path.parent.name+'.npz')
    return original_load(path,*args,**kwargs)
np.load=load_saved
audit.write=lambda path,value:(DEST/('episode_'+value['stage']+'_'+str(value['seed'])+'.json')).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
max_error=0.;projections=0;physical=[]
for spec in schedule:
    folder=OUT/'actions'/spec['id'];q=np.load(folder/'request_inputs.npz');train=np.load(folder/'training_input.npz');contract=read(folder/'fitted_contract_actual.json');physical.append(read(folder/'physical_process_cost.json'))
    if spec['stage']=='synthetic':co,px,cx,ii,yy=(synthetic[k] for k in ['codes','P12','C12','ids','y'])
    else:co,px,cx,ii,yy=codes,p12,c12,ids,truth
    ix=q['training_indices'];x=px if spec['arm']=='T' else cx
    assert len(ix)==spec['known_rows'] and np.array_equal(q['train_X'],x[ix]) and np.array_equal(q['training_y'],yy[ix]) and np.array_equal(q['training_ids'],ii[ix]) and np.array_equal(q['training_codes'],co[ix])
    assert np.array_equal(train['X'],q['train_X']) and np.array_equal(train['y'],q['training_y'])
    if spec['arm']=='C':
        y=np.load(folder/'validated_training_y.npz')['y'];assert np.array_equal(y,yy[ix].astype(y.dtype));assert np.allclose([y.mean(),y.std()+1e-20],[contract['target_mean'],contract['target_scale']],atol=1e-12,rtol=1e-12)
        assert contract['categorical_indices']==list(range(12)) and contract['ordinal_categories']==[sorted(set(x[ix,j])) for j in range(12)]
    else:
        y=yy[ix].astype(np.float32).astype(float);assert np.allclose([y.mean(),y.std()],[contract['target_mean'][0],contract['target_scale'][0]],atol=1e-12,rtol=1e-12)
    for name in spec['predict_kinds']:
        qi=q['indices_'+name];expected=co[qi].copy()
        if name=='changed_pool':expected[:,0]=(expected[:,0]+1)%4
        qx=np.eye(4,dtype=np.float32)[expected].reshape(len(qi),48) if spec['arm']=='T' else np.array(list('ACGU'))[expected]
        assert np.array_equal(q['codes_'+name],expected) and np.array_equal(q['query_'+name],qx) and np.array_equal(q['ids_'+name],ii[qi])
        z=np.load(folder/name/'prediction.npz');p=z['prediction'];assert p.shape==(len(qi),) and np.isfinite(p).all();prec=read(folder/name/'forward_precision_actual.json');assert prec['views']==8 and prec.get('training_state_isolated',prec.get('training_snapshot_unchanged'))
        expected_p=z['raw_views'].mean(0) if spec['arm']=='T' else z['view_means'].mean(0)
        assert np.allclose(p,expected_p,atol=1e-5,rtol=1e-5);max_error=max(max_error,float(abs(p-expected_p).max()));projections+=1
for stage,seeds in [('main',plan['seeds']),('repeat',plan['repeat_seeds'])]:
    for seed in seeds:audit.audit_episode(stage,seed,plan,data)
repeat=[]
for seed in plan['repeat_seeds']:
    count=0;error=0.
    for spec in schedule:
        if spec['stage']!='repeat' or spec['seed']!=seed:continue
        for name in spec['predict_kinds']:
            a=np.load(OUT/'actions'/spec['id']/name/'prediction.npz')['prediction'];b=np.load(OUT/'actions'/spec['id'].replace('repeat_','main_',1)/name/'prediction.npz')['prediction'];assert np.allclose(a,b,**plan['repeat_tolerance']);error=max(error,float(abs(a-b).max()));count+=1
    assert count==24;repeat.append({'seed':seed,'predictions_checked':count,'maximum_difference':error})
final=pd.read_csv(OUT/'final_discovery.csv');cross=pd.read_csv(OUT/'final_cross_evaluation_2x2.csv');paired=pd.read_csv(OUT/'paired_per_seed.csv');cold=pd.read_csv(OUT/'cold_replay_costs_per_seed_arm.csv');benefits=[];ratios=[]
assert (len(pd.read_csv(OUT/'discovery_curve.csv')),len(final),len(pd.read_csv(OUT/'native_holdout_curve.csv')),len(cross))==(300,60,360,120)
for seed in plan['seeds']:
    f=final[final.seed==seed].set_index('arm');p=paired[paired.seed==seed].iloc[0];benefit=f.loc['T','discovery_regret']-f.loc['C','discovery_regret'];assert abs(benefit-p.regret_benefit_T_minus_C)<1e-12;benefits.append(benefit)
    cost=cold[(cold.stage=='main')&(cold.seed==seed)].set_index('arm');ratio=cost.loc['C','full_cold_replay_wall_seconds']/cost.loc['T','full_cold_replay_wall_seconds'];assert abs(ratio-p.C_over_T_full_cold_replay_cost)<1e-12;ratios.append(ratio)
draws=np.load(OUT/'bootstrap_resampling.npz')['paired_seed_indices'];assert np.array_equal(draws,np.random.default_rng(plan['bootstrap']['logical_seed']).integers(0,30,size=(10000,30)))
v=np.array(benefits);interval=np.quantile(v[draws].mean(1),[.025,.975]);summary=read(OUT/'primary_comparison.json');assert np.allclose([v.mean(),np.median(v),*interval,np.median(ratios)],[summary[k] for k in ['mean_benefit','median_benefit','CI95_lower','CI95_upper','median_per_seed_C_over_T_full_cold_cost_ratio']],atol=1e-12,rtol=1e-12)
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.budget_contract import validate_completed
ledger=read(OUT/'call_ledger.json');validate_completed(read(CFG/'expected_completion.json'),ledger,physical);assert abs(sum(p['full_process_wall_seconds'] for p in physical)-ledger['GPU_seconds'])<1e-6
assert len(physical)==466 and projections==802 and read(OUT/'delivery_review/postprocess_complete.json')['status']=='PASS_CANONICAL_FEATURE_PROVENANCE_AND_COST_SCOPE'
value={'status':'PASS_LOCAL_SAVED_TRAJECTORIES_METRICS_BOOTSTRAP_AND_COSTS','contexts':466,'prediction_projections':802,'main_paired_seeds':30,'repeat_paired_seeds':3,'repeat_checks':repeat,'maximum_projected_eight_view_mean_error':max_error,'full_native_probability_matrix_audit':'PASS remote independent_array_audit.json; full original arrays retained in local complete archive, not expanded in working projection','CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start,'new_model_calls':0}
(DEST/'COMPLETE.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps(value))
