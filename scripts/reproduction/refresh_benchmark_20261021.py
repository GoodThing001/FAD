"""Checkpointed paired-split model/feature benchmark; no historical data imports."""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,rankdata
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from joblib import Parallel,delayed
from scripts.reproduction.refresh_features_20261021 import sequence_blocks,combine,feature_combinations

ROOT=Path(__file__).resolve().parents[2]
MODELS=['Ridge','SVR','RF','ET','GBR','XGB','LGBM','CatBoost']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(p)
def spearman(a,b):
    if np.std(a)==0 or np.std(b)==0:return 0.0
    return float(pearsonr(rankdata(a),rankdata(b))[0])
def metrics(y,p):
    k=max(1,int(np.ceil(len(y)*.1)))
    a=set(np.argsort(y)[:k]);b=set(np.argsort(p)[:k])
    return {'spearman':spearman(y,p),'mae':float(np.abs(y-p).mean()),'rmse':float(np.sqrt(np.mean((y-p)**2))),
            'top10_recall':len(a&b)/k,'best10_regret':float(np.min(y[np.argsort(p)[:10]])-np.min(y))}
def make_model(name,seed):
    if name=='Ridge':return Ridge(alpha=10)
    if name=='SVR':return SVR(C=10,epsilon=.5,gamma='scale')
    if name=='RF':return RandomForestRegressor(n_estimators=300,min_samples_leaf=3,max_features=.7,random_state=seed,n_jobs=1)
    if name=='ET':return ExtraTreesRegressor(n_estimators=300,min_samples_leaf=3,max_features=1.,random_state=seed,n_jobs=1)
    if name=='GBR':return GradientBoostingRegressor(n_estimators=400,max_depth=3,min_samples_leaf=3,learning_rate=.03,loss='huber',random_state=seed)
    if name=='XGB':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=500,max_depth=3,learning_rate=.03,subsample=.8,colsample_bytree=.8,reg_lambda=5,n_jobs=1,random_state=seed,tree_method='hist',device='cpu')
    if name=='LGBM':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=500,num_leaves=15,learning_rate=.03,min_child_samples=20,reg_lambda=5,n_jobs=1,random_state=seed,verbosity=-1)
    if name=='CatBoost':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=500,depth=5,learning_rate=.03,l2_leaf_reg=5,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False,task_type='CPU')
    raise ValueError(name)

def select(X,y,selector,seed):
    valid=np.flatnonzero(np.ptp(X,axis=0)>1e-10)
    if not len(valid):raise ValueError('No varying features in training fold')
    if selector=='all':return valid
    if selector=='spearman':scores=np.array([abs(spearman(X[:,j],y)) for j in valid])
    elif selector=='mi':scores=mutual_info_regression(X[:,valid],y,random_state=seed)
    elif selector=='tree':scores=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=5,max_features='sqrt',n_jobs=1,random_state=seed).fit(X[:,valid],y).feature_importances_
    else:raise ValueError(selector)
    return valid[np.argsort(-scores,kind='stable')[:100]]

def fit_cell(recipe,blocks,names,y,ids,tr,te,seed,split,out):
    key=f'{split}_{seed}_{recipe["model"]}_{recipe["features"]}_{recipe["selector"]}_{recipe["target"]}'
    done=out/(key+'.json');predfile=out/(key+'.csv')
    if done.exists():
        row=json.loads(done.read_text());assert digest(predfile)==row['prediction_sha256'];return row
    t=time.time();X,fn=combine(blocks,names,recipe['features'])
    if not np.isfinite(X).all():raise ValueError('Nonfinite input features')
    ix=select(X[tr],y[tr],recipe['selector'],seed)
    sc=StandardScaler().fit(X[tr][:,ix]);a=sc.transform(X[tr][:,ix]);b=sc.transform(X[te][:,ix])
    yt=y[tr].copy()
    if recipe['target']=='winsor':yt=np.clip(yt,*np.percentile(yt,[2.5,97.5]))
    elif recipe['target']=='rank':yt=rankdata(yt)/len(yt)
    elif recipe['target']!='raw':raise ValueError('Unknown target transform')
    model=make_model(recipe['model'],seed);model.fit(a,yt);p=model.predict(b)
    # Rank-target predictions need a training-only scale mapping for MAE/RMSE.
    if recipe['target']=='rank':p=np.quantile(y[tr],np.clip(p,0,1))
    if not np.isfinite(p).all():raise ValueError('Nonfinite predictions')
    df=pd.DataFrame({'canonical_index':te,'candidate_id':ids[te],'truth':y[te],'prediction':p})
    tmp=predfile.with_suffix('.csv.tmp');df.to_csv(tmp,index=False);tmp.replace(predfile)
    row={'seed':seed,'split':split,**recipe,'n_train':len(tr),'n_test':len(te),'n_input_features':len(fn),'n_selected':len(ix),
         **metrics(y[te],p),'seconds':time.time()-t,'prediction_file':predfile.name,'prediction_sha256':digest(predfile),
         'selected_features':[fn[j] for j in ix]}
    atomic_json(done,row);return row

def load_data(args):
    df=pd.read_csv(ROOT/args.data);manifest=json.loads((ROOT/'data/active_dataset.json').read_text())
    assert digest(ROOT/args.data).upper()==manifest['sha256'].upper()
    assert df.Sequence.is_unique and np.isfinite(df.gbsa).all()
    blocks,names=sequence_blocks(df.Sequence)
    if args.features:
        f=pd.read_csv(ROOT/args.features)
        assert f.Sequence.is_unique and set(f.Sequence)==set(df.Sequence)
        f=f.set_index('Sequence').loc[df.Sequence];assert all(c.startswith('nupack_') for c in f)
        blocks['N']=f.to_numpy(np.float32);names['N']=f.columns.tolist()
    return df,blocks,names

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--features',default='');ap.add_argument('--phase',choices=['sequence','structure','selection','confirmation','motif'],default='sequence');ap.add_argument('--seeds',type=int,default=30);ap.add_argument('--seed-start',type=int,default=21001);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--recipes',default='');ap.add_argument('--models',default=','.join(MODELS));ap.add_argument('--output',required=True);ap.add_argument('--log-dir',required=True);args=ap.parse_args()
    out=ROOT/args.output;ck=ROOT/args.log_dir;ck.mkdir(exist_ok=True,parents=True);cells=ck/'cells';cells.mkdir(exist_ok=True)
    df,blocks,names=load_data(args);y=df.gbsa.to_numpy();ids=df.candidate_id.to_numpy()
    if args.recipes:recipes=json.loads((ROOT/args.recipes).read_text())['recipes']
    elif args.phase=='selection':recipes=[dict(model=m,features='PKWEN',selector=s,target=t) for m in ['ET','XGB','SVR'] for s,t in itertools.product(['all','spearman','mi','tree'],['raw','rank','winsor'])]
    else:recipes=[dict(model=m,features=f,selector='all',target='raw') for f in feature_combinations(args.phase=='structure') for m in args.models.split(',')]
    identity={'data_sha256':digest(ROOT/args.data),'features_sha256':digest(ROOT/args.features) if args.features else None,
              'source_sha256':digest(__file__),'feature_source_sha256':digest(Path(__file__).with_name('refresh_features_20261021.py')),
              'recipes':recipes,'seeds':list(range(args.seed_start,args.seed_start+args.seeds)),'phase':args.phase}
    fp=ck/'fingerprint.json'
    if fp.exists():assert json.loads(fp.read_text())==identity,'Resume identity changed'
    else:atomic_json(fp,identity)
    allrows=[]
    for seed in identity['seeds']:
        if args.phase=='motif':
            # Blocks are data-design groups, not WT mutation counts.
            groups=df.Sequence.str[114:119].to_numpy();tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(df,groups=groups));assert not set(groups[tr])&set(groups[te]);split='motif115_119'
        else:tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=seed);split='random'
        atomic_json(ck/f'split_{seed}.json',{'train':tr.tolist(),'test':te.tolist(),'split':split})
        # Reuse worker processes, keep nested BLAS/model threads fixed at one.
        rows=Parallel(n_jobs=args.workers)(delayed(fit_cell)(r,blocks,names,y,ids,tr,te,seed,split,cells) for r in recipes)
        allrows.extend(rows)
        pd.DataFrame([{k:v for k,v in r.items() if k!='selected_features'} for r in allrows]).to_csv(out,index=False)
        atomic_json(ck/'progress.json',{'phase':args.phase,'completed_seeds':len(allrows)//len(recipes),'rows':len(allrows),'expected_rows':args.seeds*len(recipes),'last_seed':seed})
        print(json.dumps({'seed':seed,'phase':args.phase,'rows':len(allrows),'expected':args.seeds*len(recipes)}),flush=True)
    assert len(allrows)==args.seeds*len(recipes)
if __name__=='__main__':main()
