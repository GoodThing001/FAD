"""Current-data pool protocol, seed streams and recorded call accounting."""
from pathlib import Path
import json,time
import numpy as np
from scipy.stats import rankdata,pearsonr

ROOT=Path(__file__).resolve().parents[3]
TAG='bo_pool_refresh_20261028';CFG=ROOT/'configs/experiments'/TAG;OUT=ROOT/'reports'/TAG
ARMS=('R','T','E','L','K')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)

def seed32(*parts):return int(np.random.SeedSequence([20261028,*map(int,parts)]).generate_state(1,dtype=np.uint32)[0])

def order(scores,ids):return np.lexsort((np.asarray(ids,dtype=str),np.asarray(scores)))

def split(n,seed):
    permutation=np.random.default_rng(seed32(seed,1)).permutation(n)
    return permutation[401:601],permutation[601:],permutation[:401]

def validation_positions(n,seed):
    permutation=np.random.default_rng(seed32(seed,2)).permutation(n)
    v=permutation[:int(np.ceil(.2*n))];f=permutation[len(v):]
    return f,v

def p12(sequences,positions):
    codes=np.array([['ACGU'.index(s[p-1]) for p in positions] for s in sequences],dtype=np.int8)
    return np.eye(4,dtype=np.float32)[codes].reshape(len(codes),48),codes

def metric(y,p,ids):
    y=np.asarray(y);p=np.asarray(p);assert len(y)==len(p) and np.isfinite(p).all()
    k=int(np.ceil(len(y)/10));a=order(y,ids);b=order(p,ids)
    return {'spearman':0. if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
      'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(y[b[:10]].min()-y.min()),
      'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}

class Ledger:
    def __init__(self,plan):
        self.plan=plan;self.started=time.time();self.counts={}
        write(OUT/'GPU_stage_start.json',{'time_unix':self.started,'cap_seconds':plan['gpu_wall_seconds']})
        self.save()
    def check(self):
        if time.time()-self.started>=self.plan['gpu_wall_seconds']:raise TimeoutError('cumulative_GPU_wall_cap')
    def add(self,key,n=1):
        self.check();new=self.counts.get(key,0)+n
        if key in self.plan['call_caps']:assert new<=self.plan['call_caps'][key],key+'_cap'
        self.counts[key]=new;self.save()
    def save(self):write(OUT/'call_ledger.json',{'counts':self.counts,'GPU_wall_seconds':time.time()-self.started,'started_unix':self.started})

def checks():
    ids=np.array(['b','a','c']);pred=np.array([-3.,-3.,1.])
    assert order(pred,ids).tolist()==[1,0,2]
    members=np.array([[-5.,-1.],[-4.,-2.],[-3.,-3.],[-2.,-4.],[-1.,-5.]])
    assert np.allclose(np.quantile(members,.1,axis=0,method='linear'),[-4.6,-4.6])
    a,b,q=split(2004,170001)
    assert len(a)==200 and len(b)==1403 and len(q)==401 and len(set(a)|set(b)|set(q))==2004
    f,v=validation_positions(200,170001);assert len(v)==40 and not set(f)&set(v)
    rng=np.random.default_rng(seed32(170001,3));remaining=b.copy();queried=[]
    for batch in range(5):
        chosen=rng.choice(remaining,20,replace=False);queried.extend(chosen);remaining=remaining[~np.isin(remaining,chosen)]
    assert len(queried)==len(set(queried))==100 and not set(queried)&set(q)
    write(OUT/'formula_and_protocol_checks.json',{'status':'PASS_ARRAY_AND_INTERFACE_CHECKS','model_calls':0,
      'lower_scores_preferred':True,'ties_candidate_id':True,'quantile_method':'linear','shared_disjoint_split':True,
      'five_batches_no_duplicates':True,
      'interpretation':'array and interface checks only; fitted-state audit is separate'})
