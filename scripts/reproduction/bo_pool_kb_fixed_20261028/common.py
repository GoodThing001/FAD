"""Fixed-epoch KB identity, inherited budget and physical action records."""
from pathlib import Path
import json,time
import numpy as np
from scripts.reproduction.bo_pool_refresh_20261028.common import seed32,order,split,validation_positions,p12,metric

ROOT=Path(__file__).resolve().parents[3];TAG='bo_pool_kb_fixed_20261028'
CFG=ROOT/'configs/experiments'/TAG;OUT=ROOT/'reports'/TAG
OLD=ROOT/'reports/bo_pool_refresh_20261028';ARMS=('R','T','E','L','K')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)

class Ledger:
    def __init__(self,p):
        self.p=p;self.initial=dict(p['inherited_counts']);self.counts=dict(self.initial);self.started=time.time();self.action={}
        self.new_counts={};write(OUT/'GPU_stage_start.json',{'started_unix':self.started,'inherited_GPU_seconds':p['inherited_GPU_seconds'],
          'remaining_GPU_seconds':86400-p['inherited_GPU_seconds'],'cumulative_cap_seconds':86400});self.save()
    def check(self):
        if self.p['inherited_GPU_seconds']+time.time()-self.started>=86400:raise TimeoutError('inherited24h_GPU_budget_exhausted')
    def add(self,key,n=1,save=True):
        self.check();value=self.counts.get(key,0)+n
        if key in self.p['cumulative_attempt_caps'] and value>self.p['cumulative_attempt_caps'][key]:raise RuntimeError('cumulative_cap_'+key)
        self.counts[key]=value;self.new_counts[key]=self.new_counts.get(key,0)+n
        if save:self.save()
    def save(self):write(OUT/'call_ledger.json',{'counts':self.counts,'inherited_counts':self.initial,'new_counts':self.new_counts,
      'new_GPU_wall_seconds':time.time()-self.started,'cumulative_GPU_wall_seconds':self.p['inherited_GPU_seconds']+time.time()-self.started,'active_action':self.action})
    def action_start(self,**value):
        self.action=dict(value,time_unix=time.time());write(OUT/'active_action.json',self.action)
    def event(self,kind,folder,cost):
        with (OUT/'physical_actions.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'kind':kind,'path':str(Path(folder).relative_to(ROOT)),**self.action,**cost,
              'aggregation_level':'primary_action','execution_phase':TAG},allow_nan=False)+'\n')

def diagnostics(codes,chosen,known,initial,queried):
    near=np.min(np.sum(codes[chosen,None,:]!=codes[known][None,:,:],axis=2),axis=1)
    within=np.sum(codes[chosen,None,:]!=codes[chosen][None,:,:],axis=2);pair=within[np.triu_indices(len(chosen),1)]
    def keys(rows,part):return {tuple(v) for v in codes[rows,part]}
    return {'nearest_real_known_hamming':near.tolist(),'mean_nearest_hamming':float(near.mean()),
      'within_batch_mean_hamming':float(pair.mean()),'within_batch_min_hamming':int(pair.min()),
      'new_first_fragment_types':len(keys(chosen,slice(0,5))-keys(known,slice(0,5))),
      'new_second_fragment_types':len(keys(chosen,slice(5,12))-keys(known,slice(5,12))),
      'new_fragment_combinations':len(keys(chosen,slice(0,12))-keys(known,slice(0,12))),
      'cumulative_first_fragment_gain':len(keys(queried,slice(0,5))-keys(initial,slice(0,5))),
      'cumulative_second_fragment_gain':len(keys(queried,slice(5,12))-keys(initial,slice(5,12))),
      'cumulative_combination_gain':len(keys(queried,slice(0,12))-keys(initial,slice(0,12)))}
