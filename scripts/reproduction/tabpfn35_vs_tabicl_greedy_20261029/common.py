"""Frozen paths, metrics and serial model-attempt accounting."""
from pathlib import Path
import json,time,dataclasses
import numpy as np
from scipy.stats import rankdata,pearsonr
ROOT=Path(__file__).resolve().parents[3];TAG='tabpfn35_vs_tabicl_greedy_20261029';CFG=ROOT/'configs/experiments'/TAG;OUT=ROOT/'reports'/TAG
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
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
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)
def order(pred,ids):return np.lexsort((np.asarray(ids,dtype=str),np.asarray(pred)))
def metrics(y,p,ids):
    a=order(y,ids);b=order(p,ids);k=int(np.ceil(len(y)*.1))
    return {'spearman':0. if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(y[b[:10]].min()-y.min()),'MAE':float(abs(y-p).mean()),'RMSE':float(np.sqrt(((y-p)**2).mean()))}
def representations(sequences,positions):
    codes=np.array([['ACGU'.index(s[j-1]) for j in positions] for s in sequences],dtype=np.int8)
    return codes,np.eye(4,dtype=np.float32)[codes].reshape(len(codes),48),np.array(list('ACGU'))[codes]
def seed32(seed,stream):return int(np.random.SeedSequence([202610291900,int(seed),stream]).generate_state(1,dtype=np.uint32)[0])
class Ledger:
    def __init__(self,action):self.action=action;self.path=OUT/'call_ledger.json';self.counts=read(self.path)
    def add(self,key,n=1):
        limits=read(CFG/'limits.json');caps={'contexts_attempted':limits['contexts_cap'],'predicts_attempted':limits['predicts_cap'],'logical_views_charged':limits['logical_views_cap']};value=self.counts.get(key,0)+n
        if key in caps and value>caps[key]:raise RuntimeError('call_cap_'+key)
        self.counts[key]=value;self.counts['active_action']=self.action;write(self.path,self.counts);write(OUT/'actions'/self.action/'call_ledger.json',self.counts)
