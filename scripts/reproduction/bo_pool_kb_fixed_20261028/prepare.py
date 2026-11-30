"""Admit and copy unchanged arms; no model calls or old-K trajectory reuse."""
import shutil,ast
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,OLD,read,write,p12,split,seed32,order

def prepare():
    p=read(CFG/'frozen_plan.json');assert not (OUT/'seeds').exists()
    assert read(OLD/'model_COMPLETE.json')['ledger']==p['inherited_counts']
    assert read(OLD/'model_stage_cost.json')['wall_seconds']==p['inherited_GPU_seconds']
    assert read(OLD/'independent_array_audit.json')['complete_matrix']
    frame=pd.read_csv(ROOT/p['data_path']);x,codes=p12(frame.Sequence,p['positions'])
    z=np.load(OLD/'canonical_inputs.npz');assert np.array_equal(z['X'],x) and np.array_equal(z['candidate_id'],frame.candidate_id.to_numpy(dtype=str))
    np.savez_compressed(OUT/'canonical_inputs.npz',X=x,codes=codes,candidate_id=frame.candidate_id.to_numpy(dtype=str))
    for seed in p['seeds']:
        old=OLD/'seeds'/str(seed);new=OUT/'seeds'/str(seed);new.mkdir(parents=True)
        s=read(old/'split.json');initial,pool,h=split(len(frame),seed)
        assert s['initial']==initial.tolist() and s['P0']==pool.tolist() and s['holdout']==h.tolist()
        shutil.copyfile(old/'split.json',new/'split.json')
        for name in ['R','T','E','L','shared_initial_fit','shared_initial_pool','initial_uncertainty_holdout']:
            shutil.copytree(old/name,new/name)
        for arm in ['R','T','E','L']:
            write(new/arm/'REUSED.json',{'source':str((old/arm).relative_to(ROOT)),'new_model_calls':0,
              'reason':'unchanged data, split, model, streams, selected IDs and saved-array audit','original_execution_phase':'bo_pool_refresh_20261028'})
        assert not (new/'K').exists()
    ids=np.array(['b','a','c']);assert order(np.array([-3.,-3.,0.]),ids).tolist()==[1,0,2]
    q=np.quantile(np.array([[-5.,-1.],[-4.,-2.],[-3.,-3.],[-2.,-4.],[-1.,-5.]]),.1,axis=0,method='linear')
    assert np.allclose(q,[-4.6,-4.6])
    tree=ast.parse((ROOT/'scripts/reproduction'/p['tag']/'deep.py').read_text())
    fixed=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='fit_fixed')
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='validation_positions' for n in ast.walk(fixed))
    assert not any(isinstance(n,ast.Name) and n.id in ['vx','vy'] for n in ast.walk(fixed))
    write(OUT/'reuse_admission.json',{'status':'PASS_UNCHANGED_REUSE_AND_FIXED_EPOCH_INTERFACE','reused_arms':120,
      'reused_initial_states':30,'copied_old_K_states':0,'source_model_counts':p['inherited_counts'],'new_model_calls':0,
      'fixed_interface_has_no_validation_targets':True,'minimization_and_quantile_arrays':True})

if __name__=='__main__':prepare()
