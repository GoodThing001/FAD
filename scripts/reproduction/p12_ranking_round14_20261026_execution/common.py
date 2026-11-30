"""Frozen data, paired evaluation and serial attempt accounting."""
from pathlib import Path
import json,time
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
TAG='p12_ranking_round14_20261026_execution'
CFG=ROOT/'configs/experiments'/TAG
REPORT=ROOT/'reports'/TAG
FLOWS=['M','R','T','XGB','CatBoost','RF','F_EQ']
CAPS={'mlp_fits':1716,'mlp_predicts':1728,'mlp_training_forwards':2059200,'mlp_training_exposures':263577600,
      'T_contexts':66,'T_predicts':72,'T_views':576,'tree_fits':180,'tree_predicts':378}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)


def plan():return read(CFG/'frozen_plan.json')


class Budget:
    def __init__(self):self.path=REPORT/'call_ledger.json'
    def check(self):
        p=plan()
        if time.time()>=p['batch_deadline_unix']:raise TimeoutError('whole_batch_18_hours')
        d=read(self.path)
        if d['GPU_stage_wall_seconds']>=57600:raise TimeoutError('GPU_stage_16_hours')
        for k,v in CAPS.items():
            if d['attempts'][k]>v:raise RuntimeError('call_budget_'+k)
        return d
    def reserve(self,kind,unit,n=1):
        d=self.check()
        if d['attempts'][kind]+n>CAPS[kind]:raise RuntimeError('call_budget_'+kind)
        d['attempts'][kind]+=n;write(self.path,d)
        with (REPORT/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'unit':unit,'kind':kind,'n':n,'status':'ATTEMPTED','unix':time.time()})+'\n')
    def complete(self,kind,unit,n=1):
        d=read(self.path);d['completed'][kind]+=n;write(self.path,d)
        with (REPORT/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'unit':unit,'kind':kind,'n':n,'status':'COMPLETED','unix':time.time()})+'\n')


def frame():
    import pandas as pd
    from scripts.run_experiment import sha256,registry_hash
    active=read(ROOT/'data/active_dataset.json')
    assert active['dataset_id']=='fad_latest_20261021'
    path=ROOT/active['path'];assert sha256(path).upper()==registry_hash(active['dataset_id'])
    df=pd.read_csv(path)
    assert len(df)==2004 and df.Sequence.is_unique and df.Sequence.str.len().eq(149).all()
    assert np.isfinite(df.gbsa.to_numpy(float)).all()
    return df


def p12(sequences):
    from scripts.reproduction.tabicl_round10_20261025.common import p12 as existing
    return existing(sequences)


def split(seed):return read(REPORT/'splits'/f'{seed}.json')


def score(y,prediction):
    from scipy.stats import rankdata,pearsonr
    if not np.isfinite(prediction).all() or np.ptp(y)==0:raise ValueError('undefined_Spearman_or_missing_prediction')
    return 0. if np.ptp(prediction)==0 else float(pearsonr(rankdata(y),rankdata(prediction))[0])


def metrics(y,prediction,indices,energy=True):
    y=np.asarray(y);prediction=np.asarray(prediction);indices=np.asarray(indices)
    truth_order=np.lexsort((indices,np.round(y,12)));pred_order=np.lexsort((indices,np.round(prediction,12)));k=int(np.ceil(len(y)/10))
    result={'spearman':score(y,prediction),'constant_prediction':bool(np.ptp(prediction)==0),
            'top10_recall':len(set(truth_order[:k])&set(pred_order[:k]))/k,
            'best10_regret':float(np.min(y[pred_order[:10]])-np.min(y))}
    if energy:result.update(mae=float(np.mean(abs(y-prediction))),rmse=float(np.sqrt(np.mean((y-prediction)**2))))
    return result


def persist(df,seed,flow,prediction,extra=None):
    import pandas as pd
    s=split(seed);ix=np.asarray(s['test']);prediction=np.asarray(prediction);y=df.gbsa.to_numpy(float)[ix]
    assert prediction.shape==ix.shape and np.isfinite(prediction).all()
    name=f"{s['phase']}_{seed}_{flow}"
    path=REPORT/'cells'/(name+'.csv');path.parent.mkdir(exist_ok=True)
    pd.DataFrame({'canonical_index':ix,'candidate_id':df.candidate_id.to_numpy()[ix],'truth':y,
                  'prediction':prediction,'min_train_hamming':s['distance']}).to_csv(path,index=False,float_format='%.17g')
    row={'status':'COMPLETE','seed':seed,'phase':s['phase'],'flow':flow,'n_train':len(s['train']),'n_test':len(ix),
         'score_unit':'ranking_score' if flow in ['R','F_EQ'] else 'gbsa',
         **metrics(y,prediction,ix,flow not in ['R','F_EQ']),**(extra or {})}
    write(path.with_suffix('.json'),row);return row
