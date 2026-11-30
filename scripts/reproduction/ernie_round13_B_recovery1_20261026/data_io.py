"""Same-index matrix assembly and prediction evidence."""
import numpy as np,pandas as pd
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import ROOT,REPORT,out,read,write
from scripts.reproduction.rnafm_round9_20261025.common import metrics,save_csv
def frame():return pd.read_csv(ROOT/'data/latest_20261021/dataset.csv')
def matrices():
    base=np.load(out('prepare')/'P12.npy');result={'T':base}
    for arm,key in [('B','PT'),('M_B_RND','RND'),('M_B_PRIOR','PRIOR')]:result[arm]=np.concatenate([base,np.load(out('extract')/(key+'_features.npy'))],1)
    return result
def split(seed):
    d=read(REPORT/'splits'/f'{seed}.json');return np.array(d['train']),np.array(d['test']),np.array(d['min_train_hamming']),d['phase']
def persist(output,df,seed,arm,prediction,extra):
    train,test,distance,phase=split(seed);prediction=np.asarray(prediction,dtype=float)
    if prediction.shape!=(len(test),) or not np.isfinite(prediction).all():raise ValueError('prediction_finiteness_or_alignment')
    name=f'{phase}_{seed}_{arm}'
    save_csv(output/'cells'/(name+'.csv'),pd.DataFrame({'canonical_index':test,'candidate_id':df.candidate_id.iloc[test].to_numpy(),'truth':df.gbsa.iloc[test].to_numpy(float),'prediction':prediction,'min_train_hamming':distance}))
    row={'status':'PASS','seed':seed,'phase':phase,'recipe_id':arm,'n_train':len(train),'n_test':len(test),'score_unit':'normalized_rank' if arm=='B_FUSION' else 'gbsa','prediction_file':name+'.csv',**extra,**metrics(df.gbsa.iloc[test].to_numpy(float),prediction,test,arm!='B_FUSION')}
    write(output/'cells'/(name+'.json'),row);return row
