"""Label-limited one-shot selectors; no holdout or unqueried labels are accepted."""
from dataclasses import dataclass
import time
import numpy as np
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from .common import derived,write
from .geometry import Coverage,rank_weights,risk_inputs

@dataclass(frozen=True)
class Visible:
    known_codes:np.ndarray
    known_labels:np.ndarray
    known_ids:np.ndarray
    candidate_codes:np.ndarray
    candidate_ids:np.ndarray
    reference_codes:np.ndarray
    reference_ids:np.ndarray

def fit_known(runtime,view,seed,folder):
    return runtime.fit(view.known_codes,view.known_labels,view.known_ids,seed,folder)

def sensitivity(runtime,view,seed,size,folder):
    predictions=[];subsets=[]
    for member in range(8):
        rng=np.random.default_rng(derived(seed,1000+size*10+member))
        subset=np.sort(rng.choice(len(view.known_ids),int(np.floor(.8*len(view.known_ids))),replace=False))
        model=runtime.fit(view.known_codes[subset],view.known_labels[subset],view.known_ids[subset],
                          derived(seed,2000+size*10+member),folder/f'member_{member}')
        predictions.append(model.predict(view.reference_codes,view.reference_ids,'reference'))
        subsets.append(subset.tolist());del model
    values=np.asarray(predictions,dtype=np.float64);risk=np.var(values,axis=0,ddof=1)
    np.savez_compressed(folder/'sensitivity.npz',predictions=values,risk=risk)
    write(folder/'subset_mapping.json',{'subsets_local_to_L':subsets,'fraction':.8,'variance_ddof':1,'training_labels_only':True})
    return risk

def error_risk(runtime,view,seed,size,initial,folder):
    n=len(view.known_ids);oof=np.empty(n,dtype=np.float64);design=np.empty((n,52),dtype=np.float64);folds=[]
    splitter=KFold(n_splits=5,shuffle=True,random_state=derived(seed,3000+size))
    for fold,(train,test) in enumerate(splitter.split(np.arange(n))):
        model=runtime.fit(view.known_codes[train],view.known_labels[train],view.known_ids[train],derived(seed,1),folder/f'fold_{fold}')
        pred=model.predict(view.known_codes[test],view.known_ids[test],'OOF')
        oof[test]=pred;design[test]=risk_inputs(view.known_codes[test],view.known_codes[train],pred)
        folds.append({'train_local_to_L':train.tolist(),'validation_local_to_L':test.tolist()});del model
    truth=abs(view.known_labels-oof)
    reference_pred=initial.predict(view.reference_codes,view.reference_ids,'E_reference')
    target=risk_inputs(view.reference_codes,view.known_codes,reference_pred)
    forest=RandomForestRegressor(n_estimators=200,min_samples_leaf=10,max_features=1.0,bootstrap=True,n_jobs=1,random_state=derived(seed,4000+size))
    runtime.ledger.charge('risk_fits_attempted');wall=time.perf_counter();cpu=time.process_time();forest.fit(design,truth)
    risk=forest.predict(target);runtime.ledger.charge('risk_fits_completed')
    np.savez_compressed(folder/'error_risk.npz',OOF_prediction=oof,OOF_absolute_error=truth,OOF_features=design,reference_features=target,risk=risk)
    import pickle
    with (folder/'risk_forest.pkl').open('xb') as stream:pickle.dump(forest,stream)
    write(folder/'OOF_folds.json',folds);write(folder/'risk_fit_cost.json',{'wall_seconds':time.perf_counter()-wall,'CPU_seconds':time.process_time()-cpu})
    return risk

def choose(runtime,view,seed,size,budget,methods,folder,model_seed,forced=(),existing=None):
    folder.mkdir(parents=True,exist_ok=True)
    assert len(set(view.known_ids)&set(view.candidate_ids))==0
    assert list(view.known_ids)==sorted(view.known_ids)
    assert np.array_equal(np.lexsort(view.candidate_codes[:,::-1].T),np.arange(len(view.candidate_ids)))
    selected={};initial=existing or fit_known(runtime,view,model_seed,folder/'initial_context')
    risks={};weights={};denominators={};traces={}
    if 'R' in methods:
        remaining=np.setdiff1d(np.arange(len(view.candidate_ids)),np.asarray(forced,dtype=int))
        selected['R']=np.r_[np.asarray(forced,dtype=int),np.random.default_rng(derived(seed,10+size)).choice(remaining,budget,replace=False)]
    if 'G' in methods:
        pred=initial.predict(view.candidate_codes,view.candidate_ids,'G_candidates')
        available=np.ones(len(pred),dtype=bool);available[list(forced)]=False
        order=np.lexsort((np.arange(len(pred)),pred));selected['G']=np.r_[np.asarray(forced,dtype=int),[i for i in order if available[i]][:budget]]
        np.savez_compressed(folder/'G_predictions.npz',candidate_id=view.candidate_ids,prediction=pred)
    geometry=None
    if any(k in methods for k in ['D','V','E']):
        geometry=Coverage(view.candidate_codes,view.reference_codes,view.known_codes,folder/'distances.uint8' if len(view.candidate_ids)>5000 else None)
    for method in ['D','V','E']:
        if method not in methods:continue
        if method=='D':risk=np.zeros(len(view.reference_ids),dtype=np.float64)
        elif method=='V':risk=sensitivity(runtime,view,seed,size,folder/'V_contexts')
        else:risk=error_risk(runtime,view,seed,size,initial,folder/'E_contexts')
        numerator,denominator=rank_weights(risk)
        chosen,trace=geometry.select(budget,numerator,initial=forced,
                                    progress=lambda a,b:write(folder/'geometry_progress.json',{'method':method,'step':a,'budget':b}))
        selected[method]=chosen;risks[method]=risk;weights[method]=numerator;denominators[method]=denominator;traces[method]=trace
        np.savez_compressed(folder/(method+'_weights.npz'),risk=risk,numerator=numerator,denominator=np.array(denominator),reference_id=view.reference_ids)
        write(folder/(method+'_trace.json'),trace)
    write(folder/'selected_batches.json',{method:{'local_indices':indices,'candidate_ids':view.candidate_ids[indices],
          'batch_size':len(indices),'labels_revealed_during_selection':0} for method,indices in selected.items()})
    return selected,initial,geometry,weights,denominators
