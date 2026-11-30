from pathlib import Path
import json,time,dataclasses
import numpy as np
from scipy.stats import rankdata,pearsonr
ROOT=Path(__file__).resolve().parents[3];TAG='tabpfn35_native_recovery2_20261028';CFG=ROOT/'configs/experiments'/TAG;OUT=ROOT/'reports'/TAG

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def plain(v):
    if dataclasses.is_dataclass(v):return plain(dataclasses.asdict(v))
    if hasattr(v,'model_dump'):return plain(v.model_dump())
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    if v is None or isinstance(v,(str,int,float,bool)):return v
    return str(v)
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(plain(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)
def order(p,ids):return np.lexsort((np.asarray(ids,dtype=str),p))
def metrics(y,p,ids):
    k=int(np.ceil(len(y)*.1));a=order(y,ids);b=order(p,ids)
    return {'spearman':0. if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(y[b[:10]].min()-y.min()),'MAE':float(abs(y-p).mean()),'RMSE':float(np.sqrt(((y-p)**2).mean()))}
def representations(sequences,positions):
    codes=np.array([['ACGU'.index(s[j-1]) for j in positions] for s in sequences],dtype=np.int8)
    return codes,np.eye(4,dtype=np.float32)[codes].reshape(len(codes),48),np.array(list('ACGU'))[codes]

class Ledger:
    def __init__(self,action):self.action=action;self.path=OUT/'call_ledger.json';self.counts=read(self.path)
    def add(self,key,n=1):
        caps=read(CFG/'limits.json');limits={'contexts_attempted':caps['contexts_cap'],'predicts_attempted':caps['predicts_cap'],'logical_views_charged':caps['logical_views_cap']}
        value=self.counts.get(key,0)+n
        if key in limits and value>limits[key]:raise RuntimeError('call_cap_'+key)
        self.counts[key]=value;self.counts['active_action']=self.action;write(self.path,self.counts)
        write(OUT/'actions'/self.action/'call_ledger.json',self.counts)
