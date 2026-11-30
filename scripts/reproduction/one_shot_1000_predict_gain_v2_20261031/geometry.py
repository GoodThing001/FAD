"""Exact integer marginal gains for the frozen weighted coverage objective."""
import time
import numpy as np
from scipy.stats import rankdata

def hamming(left,right,block=2048):
    result=np.empty((len(left),len(right)),dtype=np.uint8)
    for start in range(0,len(left),block):
        part=np.zeros((min(block,len(left)-start),len(right)),dtype=np.uint8)
        for col in range(12):part+=(left[start:start+block,col,None]!=right[None,:,col])
        result[start:start+block]=part
    return result

def nearest(query,known):
    result=np.full(len(query),12,dtype=np.uint8)
    for start in range(0,len(known),1024):result=np.minimum(result,hamming(query,known[start:start+1024]).min(axis=1))
    return result

def rank_weights(risk):
    risk=np.asarray(risk,dtype=np.float64)
    assert np.isfinite(risk).all() and len(risk)>0
    if len(risk)==1 or np.ptp(risk)==0:return np.ones(len(risk),dtype=np.int64),1
    rank2=np.rint(2*rankdata(risk,method='average')).astype(np.int64)
    denominator=int(rank2.max()-rank2.min())
    numerator=denominator+rank2-rank2.min()
    return numerator,denominator

class Coverage:
    def __init__(self,candidates,reference,known,distance_path=None):
        self.candidates=candidates;self.reference=reference
        shape=(len(candidates),len(reference))
        self.dist=np.memmap(distance_path,mode='w+',dtype=np.uint8,shape=shape) if distance_path else np.empty(shape,dtype=np.uint8)
        for start in range(0,len(candidates),2048):self.dist[start:start+2048]=hamming(candidates[start:start+2048],reference)
        if distance_path:self.dist.flush()
        self.base=nearest(reference,known)

    def select(self,budget,weights,initial=(),progress=None):
        n,m=self.dist.shape;weights=np.asarray(weights,dtype=np.int64)
        assert len(weights)==m and budget+len(initial)<=n and weights.min()>=1
        best=self.base.astype(np.int16)**2
        chosen=list(map(int,initial));available=np.ones(n,dtype=bool)
        if chosen:
            assert len(set(chosen))==len(chosen)
            available[chosen]=False
            best=np.minimum(best,np.asarray(self.dist[chosen],dtype=np.int16).min(axis=0)**2)
        gains=np.zeros(n,dtype=np.int64)
        for start in range(0,n,2048):
            square=np.asarray(self.dist[start:start+2048],dtype=np.int16)**2
            gains[start:start+2048]=(np.maximum(best-square,0).astype(np.int64)*weights).sum(axis=1)
        traces=[]
        for step in range(budget):
            gains[~available]=-1
            picked=int(np.argmax(gains));gain=int(gains[picked]);available[picked]=False
            new=np.minimum(best,np.asarray(self.dist[picked],dtype=np.int16)**2)
            changed=np.flatnonzero(new<best)
            traces.append({'step':step+1,'candidate_index':picked,'gain_numerator':gain,'objective_numerator':int(new@weights)})
            if len(changed):
                for start in range(0,n,4096):
                    delta=np.zeros(min(4096,n-start),dtype=np.int64)
                    for chunk in range(0,len(changed),128):
                        columns=changed[chunk:chunk+128]
                        square=np.asarray(self.dist[start:start+4096,columns],dtype=np.int16)**2
                        decrease=np.maximum(best[columns]-square,0)-np.maximum(new[columns]-square,0)
                        delta+=(decrease.astype(np.int64)*weights[columns]).sum(axis=1)
                    gains[start:start+4096]-=delta
            best=new;chosen.append(picked)
            if progress and (step%25==0 or step+1==budget):progress(step+1,budget)
        return np.asarray(chosen,dtype=np.int64),traces

def risk_inputs(query,known,prediction):
    known_a={tuple(r[:5]) for r in known};known_b={tuple(r[5:]) for r in known}
    from .common import features
    return np.column_stack((features(query),np.asarray(prediction,dtype=np.float64),nearest(query,known),
        [tuple(r[:5]) in known_a for r in query],[tuple(r[5:]) in known_b for r in query])).astype(np.float64)
