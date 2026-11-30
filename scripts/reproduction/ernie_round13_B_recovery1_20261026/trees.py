"""Unchanged XGB+P12, CatBoost+PE, RF+PKE and their shared rank reference."""
from pathlib import Path
import argparse,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import Budget,plan,out,read,write,stage_clock,memory
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    with stage_clock('trees'):
        import numpy as np,pandas as pd,joblib
        from scipy.stats import rankdata
        from sklearn.preprocessing import StandardScaler
        from scripts.reproduction.refresh_benchmark_20261021 import make_model
        from scripts.reproduction.ernie_round13_B_recovery1_20261026.data_io import frame,split,persist
        df=frame();y=df.gbsa.to_numpy(float);folder=ROOT/a.log_dir;folder.mkdir(parents=True,exist_ok=True);budget=Budget();rows=[]
        mats={'B_XGB':np.load(out('prepare')/'P12.npy'),'B_CAT':np.load(out('prepare')/'PE.npy'),'B_RF':np.load(out('prepare')/'PKE.npy')}
        families={'B_XGB':'XGB','B_CAT':'CatBoost','B_RF':'RF'}
        for seed in plan()['random_seeds']+plan()['motif_seeds']:
            train,test,_,_=split(seed);bundle={};preds={}
            for arm,matrix in mats.items():
                started=time.perf_counter();active=np.flatnonzero(np.ptp(matrix[train],axis=0)>1e-10)
                scaler=StandardScaler().fit(matrix[train][:,active]);x=scaler.transform(matrix[train][:,active]);q=scaler.transform(matrix[test][:,active]);pre=time.perf_counter()-started
                model=make_model(families[arm],seed);unit=f'{seed}_{arm}'
                budget.reserve('tree_fits',unit);clock=time.perf_counter();cpu=time.process_time();model.fit(x,y[train]);fit=time.perf_counter()-clock;fitcpu=time.process_time()-cpu;budget.complete('tree_fits',unit)
                clock=time.perf_counter();preds[arm]=model.predict(q);predict=time.perf_counter()-clock
                rows.append(persist(folder,df,seed,arm,preds[arm],{'preprocessing_seconds':pre,'fit_seconds':fit,'fit_cpu_seconds':fitcpu,'prediction_seconds':predict,'feature_key':{'B_XGB':'P12','B_CAT':'PE','B_RF':'PKE'}[arm]}))
                bundle[arm]={'model':model,'active':active,'scaler':scaler,'seed':seed,'train':train,'test':test,'feature_columns':matrix.shape[1]}
                memory();budget.check()
            clock=time.perf_counter();fused=sum(rankdata(preds[k])/len(test) for k in families)/3;rank=time.perf_counter()-clock
            rows.append(persist(folder,df,seed,'B_FUSION',fused,{'rank_seconds':rank,'members':list(families)}))
            (folder/'models').mkdir(exist_ok=True);joblib.dump(bundle,folder/'models'/f'{seed}.joblib',compress=3)
            pd.DataFrame(rows).to_csv(ROOT/a.output,index=False,float_format='%.17g')
            print(seed,'three fixed tree members and original fusion complete',flush=True)
if __name__=='__main__':main()
