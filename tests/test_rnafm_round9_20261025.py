"""Leakage, frozen-grid failure, token mapping, and timing contracts."""
from __future__ import annotations

import numpy as np
from scripts.reproduction.rnafm_round9_20261025 import common as c
from scripts.reproduction.rnafm_round9_20261025.encoder import end_to_end


def synthetic():
    rng=np.random.default_rng(98)
    codes=rng.integers(0,4,size=(240,12))
    p=np.eye(4)[codes].reshape(240,48)
    blocks={"P12":p}
    blocks.update({name:rng.normal(size=(240,80)) for name in c.BLOCKS})
    y=p[:,1]*2+blocks[c.BLOCKS[0]][:,0]+rng.normal(size=240)*.2
    train,test=np.arange(180),np.arange(180,240)
    from sklearn.model_selection import KFold
    folds=[(train[a],train[b]) for a,b in KFold(3,shuffle=True,random_state=2).split(train)]
    return blocks,y,train,test,folds


def test_views_exclude_special_tokens_and_preserve_order():
    hidden=np.repeat(np.arange(151)[None,:,None],640,axis=2).astype(float)
    hidden[:,0]=1e9
    hidden[:,-1]=-1e9
    a,b=c.views(hidden)
    assert a.shape==(1,7680) and b.shape==(1,1280)
    assert np.array_equal(a.reshape(12,640)[:,0],c.POSITIONS)
    assert np.all(b[0,:640]==117) and np.all(b[0,640:]==136)


def test_outer_label_changes_do_not_change_selection_or_prediction():
    blocks,y,train,test,folds=synthetic()
    arms=("H_P12","P12_PT_ORDERED")
    first,_=c.select_heads(blocks,y,folds,44,arms)
    changed=y.copy()
    changed[test]+=10000
    second,_=c.select_heads(blocks,changed,folds,44,arms)
    assert [first[a]["chosen_index"] for a in arms]==[second[a]["chosen_index"] for a in arms]
    a,b,state,_=c.fit_transform(blocks[c.BLOCKS[0]],train,test,True,44)
    assert np.allclose(state["mean"],blocks[c.BLOCKS[0]][train][:,state["active"]].mean(0))
    assert state["train_indices"]==train.tolist()
    assert np.allclose(c.transform(blocks[c.BLOCKS[0]][test],state),b)
    h,_=c.fit_ridge(a,y[train],.01)
    hh,_=c.fit_ridge(a,changed[train],.01)
    assert np.array_equal(c.predict(b,h),c.predict(b,hh))


def test_failed_lambda_is_retained_and_blocks_selection():
    blocks,y,train,test,folds=synthetic()
    actual=c.fit_ridge
    def fail(x,y,lam):
        if lam==.001:
            raise RuntimeError("failed_configuration")
        return actual(x,y,lam)
    from unittest.mock import patch
    with patch.object(c,"fit_ridge",fail):
        selected,_=c.select_heads(blocks,y,folds,44,("H_P12",))
    assert len(selected["H_P12"]["grid"])==4
    assert selected["H_P12"]["grid"][0]["folds"][0]["status"]=="FAILED"
    assert selected["H_P12"]["status"]=="FAILED" and selected["H_P12"]["chosen_index"] is None


def test_motif_groups_are_shared_and_disjoint():
    seq=[]
    for i in range(240):
        sequence=list("A"*149)
        sequence[114:119]=list(format(i%12,"05b").replace("0","A").replace("1","C"))
        seq.append("".join(sequence))
    train,test=c.outer_split(seq,103001,"motif")
    groups=np.array([s[114:119] for s in seq])
    assert set(groups[train]).isdisjoint(groups[test])
    folds=c.inner_splits(seq,train,103001,"motif")
    assert sorted(np.concatenate([b for _,b in folds]))==sorted(train)
    assert all(set(groups[a]).isdisjoint(groups[b]) for a,b in folds)


def test_end_to_end_calls_encoder_without_cache():
    class Engine:
        forward_batches=0
        def encode(self,seq):
            self.forward_batches+=int(np.ceil(len(seq)/4))
            return np.zeros((len(seq),7680)),np.zeros((len(seq),1280))
    engine=Engine()
    state={"active":np.arange(7680),"mean":np.zeros(7680),"scale":np.ones(7680),"dimension":7680}
    head={"coef":np.zeros(7680),"intercept":0.0}
    prediction,ledger=end_to_end(engine,["A"*149]*401,("pretrained_ORDERED",),{"pretrained_ORDERED":state},head)
    assert len(prediction)==401 and ledger["forward_batches"]==101
    assert ledger["cache_used"] is False
