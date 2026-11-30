"""Frozen identities, saved-array metrics and label-independent nesting."""
from pathlib import Path
import json,time
import numpy as np
from scipy.stats import rankdata,pearsonr

ROOT=Path(__file__).resolve().parents[3]
TAG='tabicl_label_coverage_20261027';CFG=ROOT/'configs/experiments'/TAG;OUT=ROOT/'reports'/TAG

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)

def metric(y,p,indices,minimum=0):
    if len(y)==0:return {k:None for k in ['spearman','top10_recall','best10_regret','mae','rmse']}
    truth=np.lexsort((indices,np.round(y,12)));order=np.lexsort((indices,np.round(p,12)));k=int(np.ceil(len(y)/10))
    rho=None if len(y)<minimum else (0. if np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]))
    return {'spearman':rho,'top10_recall':len(set(truth[:k])&set(order[:k]))/k,
        'best10_regret':float(y[order[:10]].min()-y.min()),'mae':float(abs(y-p).mean()),'rmse':float(np.sqrt(np.mean((y-p)**2)))}

def permutation(train,seed):
    sequence=np.random.SeedSequence([202610271700,int(seed)])
    mapping={'entropy':[202610271700,int(seed)],'algorithm':'numpy.random.SeedSequence',
             'derived_uint32':int(sequence.generate_state(1,dtype=np.uint32)[0])}
    return np.random.default_rng(sequence).permutation(np.asarray(train,dtype=int)),mapping

def prepare():
    import pandas as pd
    plan=read(CFG/'frozen_plan.json');splits=read(CFG/'shared_outer_splits.json');frame=pd.read_csv(ROOT/plan['data_path'])
    z=np.load(ROOT/plan['feature_cache']);assert frame.candidate_id.tolist()==z['candidate_id'].tolist()
    assert len(frame)==2004 and frame.Sequence.str.len().eq(149).all() and z['P'].shape==(2004,48)
    assert np.array_equal(z['P'].reshape(2004,12,4).argmax(2),z['codes'])
    fragment=frame.Sequence.str[114:119].to_numpy();schedules={}
    for key,split in splits.items():
        tr=np.array(split['train']);te=np.array(split['test']);order,mapping=permutation(tr,int(key))
        assert len(set(tr)&set(te))==0 and set(tr)|set(te)==set(range(2004)) and set(order)==set(tr)
        assert frame.candidate_id.iloc[te].tolist()==split['candidate_id'] and np.array_equal(frame.gbsa.to_numpy()[te],split['truth'])
        if split['phase']=='random':assert len(tr)==1603 and len(te)==401
        else:assert not set(fragment[tr])&set(fragment[te])
        schedules[key]={'seed':int(key),'phase':split['phase'],'permutation':order.tolist(),'seed_mapping':mapping,
            'levels':{str(level):(order[:len(order) if level=='FULL' else level].tolist() if level=='FULL' or level<=len(order) else None) for level in plan['training_levels']}}
        previous=set()
        for level in plan['training_levels']:
            part=schedules[key]['levels'][str(level)]
            if part is not None:assert previous<=set(part);previous=set(part)
    write(OUT/'nested_schedule.json',schedules)
    write(OUT/'input_contract.json',{'status':'PASS_NO_MODEL_CALLS','exact_outer_indices_reused':60,
        'sampling_arguments':'training indices and fixed seed only; no labels or stored test performance',
        'nested_subsets':True,'group_outer_fragments_disjoint':True,'new_outer_splits':0,'calls':0})

