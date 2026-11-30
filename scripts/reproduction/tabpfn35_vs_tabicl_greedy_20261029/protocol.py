"""Batch commitments and an evaluator-owned finite-table label oracle."""
import time
import numpy as np
from .common import write,read,order
def select_batch(predictions,candidate_ids):
    predictions=np.asarray(predictions);assert predictions.shape==(len(candidate_ids),) and np.isfinite(predictions).all()
    return order(predictions,candidate_ids)[:20]
class Oracle:
    def __init__(self,truth,initial,pool,holdout,ids):
        self._truth=np.asarray(truth);self.initial=np.array(initial);self.pool=np.array(pool);self.holdout=np.array(holdout);self.ids=np.asarray(ids);self.queried=[];self.pending=None
        assert not set(initial)&set(pool) and not set(initial)&set(holdout) and not set(pool)&set(holdout)
    def initial_labels(self):return self._truth[self.initial].copy()
    def submit(self,chosen,folder):
        chosen=np.array(chosen,dtype=int);assert self.pending is None and len(chosen)==20 and len(set(chosen))==20
        assert set(chosen)<=set(self.pool)-set(self.queried) and not set(chosen)&set(self.holdout)
        write(folder/'commit.json',{'indices':chosen.tolist(),'candidate_ids':self.ids[chosen].tolist(),'committed_unix':time.time(),'batch_complete_before_reveal':True});self.pending=(chosen.copy(),folder)
    def reveal(self,chosen):
        assert self.pending is not None;expected,folder=self.pending;assert np.array_equal(chosen,expected)
        receipt=read(folder/'commit.json');assert receipt['indices']==expected.tolist()
        values=self._truth[expected].copy();write(folder/'return.json',{'indices':expected.tolist(),'candidate_ids':self.ids[expected].tolist(),'labels':values.tolist(),'committed_unix':receipt['committed_unix'],'revealed_unix':time.time(),'source':'existing table oracle; no new measurement'})
        self.queried.extend(expected.tolist());self.pending=None;return values
    def discovery(self):
        q=np.array(self.queried);ranked=self.pool[order(self._truth[self.pool],self.ids[self.pool])];minimum=float(self._truth[self.pool].min());optimal=set(self.pool[self._truth[self.pool]==minimum]);hits=[i for i,v in enumerate(q) if int(v) in optimal];first=hits[0]//20+1 if hits else None
        return {'discovery_regret':float(self._truth[q].min()-minimum),'pool_top10_recall':len(set(q)&set(ranked[:141]))/141,'cumulative_best_gbsa':float(self._truth[np.r_[self.initial,q]].min()),'newly_discovered_best_gbsa':float(self._truth[q].min()),'pool_optimum_gbsa':minimum,'first_optimal_hit_batch':first,'queries_to_first_optimum_batch_upper_bound':20*first if first is not None else None,'optimum_not_hit_within_budget':first is None}
def diagnostics(codes,chosen,known,initial,queried):
    near=(codes[chosen,None,:]!=codes[known][None,:,:]).sum(-1).min(1);pair=(codes[chosen,None,:]!=codes[chosen][None,:,:]).sum(-1)[np.triu_indices(20,1)]
    def keys(rows,part):return {tuple(v) for v in codes[rows,part]}
    value={'nearest_real_known_hamming':near.tolist(),'mean_nearest_hamming':float(near.mean()),'within_batch_mean_hamming':float(pair.mean()),'within_batch_min_hamming':int(pair.min())}
    for name,part in [('first_fragment',slice(0,5)),('second_fragment',slice(5,12)),('fragment_combinations',slice(0,12))]:
        value['new_'+name]=len(keys(chosen,part)-keys(known,part));value['cumulative_'+name+'_gain']=len(keys(queried,part)-keys(initial,part))
    return value
