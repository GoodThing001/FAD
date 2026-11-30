"""Paired availability upper bound and OOF predicted-dock diagnostic, outside mainline."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,KFold
from sklearn.preprocessing import StandardScaler
from scripts.reproduction.refresh_benchmark_20261021 import load_data,make_model,metrics,atomic_json,digest
from scripts.reproduction.refresh_features_20261021 import combine

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--features',required=True);ap.add_argument('--seeds',type=int,default=30);ap.add_argument('--seed-start',type=int,default=21001);ap.add_argument('--output',required=True);ap.add_argument('--log-dir',required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parents[2];df,blocks,names=load_data(args);y=df.gbsa.to_numpy();dock=df.dock.to_numpy();ck=root/args.log_dir;ck.mkdir(parents=True,exist_ok=True);cells=ck/'cells';cells.mkdir(exist_ok=True);out=root/args.output
    identity={'data':digest(root/args.data),'features':digest(root/args.features),'source':digest(__file__),'seeds':list(range(args.seed_start,args.seed_start+args.seeds))};fp=ck/'fingerprint.json'
    if fp.exists():assert json.loads(fp.read_text())==identity
    else:atomic_json(fp,identity)
    rows=[]
    for seed in identity['seeds']:
        tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=seed);atomic_json(ck/f'split_{seed}.json',{'train':tr.tolist(),'test':te.tolist()})
        for key in ['P','PKWEN']:
            X,_=combine(blocks,names,key);X=X[:,np.ptp(X[tr],axis=0)>1e-10]
            for arm in ['gbsa_only','observed_dock','predicted_dock']:
                name=f'{seed}_{key}_{arm}';done=cells/(name+'.json');pf=cells/(name+'.csv')
                if done.exists():
                    row=json.loads(done.read_text());assert digest(pf)==row['prediction_sha256']
                else:
                    t=time.time();a=X[tr];b=X[te]
                    if arm=='observed_dock':a=np.column_stack([a,dock[tr]]);b=np.column_stack([b,dock[te]])
                    elif arm=='predicted_dock':
                        z=np.empty(len(tr))
                        for it,iv in KFold(n_splits=3,shuffle=True,random_state=seed).split(tr):
                            sc=StandardScaler().fit(a[it]);m=make_model('XGB',seed);m.fit(sc.transform(a[it]),dock[tr][it]);z[iv]=m.predict(sc.transform(a[iv]))
                        sc=StandardScaler().fit(a);m=make_model('XGB',seed);m.fit(sc.transform(a),dock[tr]);zt=m.predict(sc.transform(b));a=np.column_stack([a,z]);b=np.column_stack([b,zt])
                    sc=StandardScaler().fit(a);m=make_model('XGB',seed);m.fit(sc.transform(a),y[tr]);p=m.predict(sc.transform(b))
                    pd.DataFrame({'canonical_index':te,'truth':y[te],'prediction':p}).to_csv(pf,index=False)
                    row={'seed':seed,'model':'XGB_auxiliary','features':key+'_'+arm,'selector':'all','target':'raw','split':'random','arm':arm,**metrics(y[te],p),'seconds':time.time()-t,'prediction_file':pf.name,'prediction_sha256':digest(pf),'candidate_time_requirement':'observed docking required; availability upper bound' if arm=='observed_dock' else 'sequence only'};atomic_json(done,row)
                rows.append(row);pd.DataFrame(rows).to_csv(out,index=False)
        print(json.dumps({'phase':'dock_auxiliary','seed':seed,'rows':len(rows)}),flush=True)
if __name__=='__main__':main()
