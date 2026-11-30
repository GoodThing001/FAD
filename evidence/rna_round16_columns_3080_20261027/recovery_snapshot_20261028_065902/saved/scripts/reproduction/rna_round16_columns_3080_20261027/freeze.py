"""Freeze the complete narrow-column matrix after bounded resource measurement."""
import json,time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit,train_test_split
from .common import ROOT,OUT,CFG,plan,write


def freeze(workers,results,parallel_wall):
    p=plan();frame=pd.read_csv(ROOT/p['data_path']);z=np.load(ROOT/p['feature_cache'])
    assert len(frame)==2004 and frame.Sequence.str.len().eq(149).all()
    assert frame.candidate_id.tolist()==z['candidate_id'].tolist()
    positions=[115,116,117,118,119,133,134,135,136,137,138,139]
    codes=np.array([['ACGU'.index(s[i-1]) for i in positions] for s in frame.Sequence])
    assert np.array_equal(codes,z['codes']) and np.array_equal(np.eye(4,dtype=np.float32)[codes].reshape(2004,48),z['P'])
    assert set(z.files)=={'P','extra','feature_ids','candidate_id','codes'}
    active=json.loads((ROOT/'data/active_dataset.json').read_text(encoding='utf-8'));assert active['dataset_id']=='fad_latest_20261021'
    groups=frame.Sequence.str[114:119].to_numpy();indices=np.arange(2004);manifest={}
    for phase,seeds in [('random',p['random_seeds']),('group',p['group_seeds'])]:
        for seed in seeds:
            if phase=='random':tr,te=train_test_split(indices,test_size=.2,random_state=seed)
            else:
                tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(indices,groups=groups))
                assert not set(groups[tr])&set(groups[te])
            manifest[str(seed)]={'seed':seed,'phase':phase,'train':tr.tolist(),'test':te.tolist()}
    reference=json.loads((OUT/'main_shared_split_reference.json').read_text(encoding='utf-8'))
    assert all(manifest[key]==value for key,value in reference.items())
    ids=z['feature_ids'].tolist();assert len(ids)==4946 and len(set(ids))==4946
    maximum=(1+len(ids)+48)*60
    seconds_per_unit=parallel_wall/2 if workers==2 else max(results[c]['cost']['total_seconds'] for c in ['serial_P','serial_single'])
    projection=maximum*seconds_per_unit
    frozen={**p,'status':'FROZEN_BACKGROUND_COLUMN_MATRIX','workers':workers,'units_per_seed':4995,'seeds':60,
        'context_attempt_cap':maximum,'prediction_attempt_cap':maximum,'view_cap':maximum*8,'prediction_outputs_expected':maximum,
        'technical_calls_separate':{'contexts':4,'predicts':4,'views':32},'started_freeze_unix':time.time(),
        'wall_cap_seconds':min(30*86400,max(86400,int(projection*2+7200))),
        'unfiltered_serial_or_parallel_runtime_projection_seconds':projection,
        'projection_basis':'measured pair throughput, no assumed constant-column savings; twofold execution margin plus7200s, at most30days',
        'GPU_allocator_per_process_GiB':4. if workers==2 else 8.,'source_features':ids,
        'existing_5090_split_exact_matches':len(reference),
        'scope':'4946 canonical single-column additions and48 P12 one-hot column deletions, each paired with local3080 T0 on all60 splits',
        'original_full_round_complete':False,'AF_included':False,'confirmation_authorized':False}
    write(CFG/'background_frozen.json',frozen);write(OUT/'shared_splits.json',manifest)
    write(OUT/'freeze_decision.json',{'status':'READY_FOR_BACKGROUND','complete_numeric_columns':4946,'P_columns_removed_individually':48,
        'contexts_maximum':maximum,'views_maximum':maximum*8,'workers':workers,'wall_cap_seconds':frozen['wall_cap_seconds'],
        'estimate_seconds':projection,'resource_decision_from':str(OUT/'technical/decision.json')})
