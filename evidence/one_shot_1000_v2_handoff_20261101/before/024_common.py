"""Current data identity, representations and atomic records."""
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
TAG='one_shot_1000_predict_gain_v2_20261031'
V1='one_shot_1000_design_v1_20261030'
CFG=ROOT/'configs/experiments'/TAG
OUT=ROOT/'reports'/TAG
EVIDENCE=ROOT/'evidence'/TAG
BASES='ACGU'
POSITIONS=(115,116,117,118,119,133,134,135,136,137,138,139)
SCENARIOS=((200,900),(400,900),(800,600))

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    return x
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)
def table(path,rows,fields=None):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(rows[0])
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()})
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def derived(seed,stream):return int(np.random.SeedSequence([2026103101,int(seed),int(stream)]).generate_state(1,dtype=np.uint32)[0])
def codes(sequences):return [''.join(s[i-1] for i in POSITIONS) for s in sequences]
def encoded(keys):return np.asarray([[BASES.index(c) for c in key] for key in keys],dtype=np.uint8).reshape(-1,12)
def features(code_array):return np.eye(4,dtype=np.float32)[code_array].reshape(-1,48)
def decode(array):return [''.join(BASES[int(b)] for b in row) for row in array]
def sequence(key,reference):
    value=list(reference)
    for index,base in zip(POSITIONS,key):value[index-1]=base
    return ''.join(value)
def code_number(key):
    number=0
    for b in key:number=4*number+BASES.index(b)
    return number
def candidate_id(key):return f'PGV2_{code_number(key):08d}'
def data():
    active=read(ROOT/'data/active_dataset.json')
    registered=[r for r in rows(ROOT/'data/registry.csv') if r['dataset_id']==active['dataset_id']]
    assert len(registered)==1 and active['dataset_id']=='fad_latest_20261021'
    path=ROOT/active['path'];digest=hashlib.sha256(path.read_bytes()).hexdigest().upper()
    assert digest==active['sha256'].upper()==registered[0]['sha256'].upper()
    frame=sorted(rows(path),key=lambda r:r['candidate_id']);reference=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
    assert len(frame)==2004 and len({r['Sequence'] for r in frame})==2004
    assert all(len(r['Sequence'])==149 and all(r['Sequence'][i]==reference[i] for i in range(149) if i+1 not in POSITIONS) for r in frame)
    keys=codes([r['Sequence'] for r in frame]);array=encoded(keys)
    return frame,keys,array,features(array),np.asarray([float(r['gbsa']) for r in frame],dtype=np.float64),digest
def metrics(y,p):
    from scipy.stats import rankdata,pearsonr
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    assert len(y)==len(p) and np.isfinite(p).all()
    return {'spearman':None if np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p)).statistic),
            'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}

class Ledger:
    def __init__(self):
        self.path=OUT/'call_ledger.json';self.plan=read(CFG/'frozen_plan.json')
        self.values=read(self.path) if self.path.exists() else {k:0 for k in ['model_loads_attempted','model_loads_completed','contexts_attempted','contexts_completed','predicts_attempted','predicts_returned','predicts_completed','views_charged','views_completed','risk_fits_attempted','risk_fits_completed']}
        write(self.path,self.values)
    def charge(self,key,n=1):
        assert time.time()<self.plan['task_deadline_unix'],'task_deadline'
        limit=self.plan['limits'].get(key,float('inf'))
        assert self.values[key]+n<=limit,'budget_'+key
        self.values[key]+=n;write(self.path,self.values)

class BatchOracle:
    """Reveal only after the complete batch is durably recorded."""
    def __init__(self,labels,allowed):self.__labels=labels;self.allowed=set(map(int,allowed))
    def reveal(self,selected,budget,submission_path):
        selected=list(map(int,selected))
        assert len(selected)==budget and len(set(selected))==budget and set(selected)<=self.allowed
        write(submission_path,{'selected_indices':selected,'batch_size':budget,'submitted_before_reveal':True})
        return np.asarray([self.__labels[i] for i in selected],dtype=np.float64)
