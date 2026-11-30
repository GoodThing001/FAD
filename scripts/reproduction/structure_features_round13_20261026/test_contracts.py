"""Synthetic array assertions only; no real sequence table or model is opened."""
import json
from pathlib import Path
import importlib.util
import numpy as np


def check():
    path=Path(__file__).with_name("readouts.py")
    spec=importlib.util.spec_from_file_location("round13_draft_readouts",path)
    r=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    seq=("ACGU"*38)[:149]
    a,b=r.nucleicbert_tokens(seq),r.ernie_tokens(seq)
    assert a.shape==b.shape==(151,)
    assert (a[0],a[-1])==(3,4) and (b[0],b[-1])==(0,2)
    assert all(a[p]==r.NB_IDS[seq[p-1]] and b[p]==r.ERNIE_IDS[seq[p-1]] for p in r.POSITIONS)
    schedule=r.mask_schedule(); masked=r.masked_inputs(seq)
    assert len(schedule)==len(set(schedule))==78 and len(r.PAIRS)==66
    assert sum(len(x)==1 for x in schedule)==12 and sum(len(x)==2 for x in schedule)==66
    for row,positions in enumerate(schedule):
        assert tuple(np.flatnonzero(masked[row]!=a))==positions
        assert masked[row,0]==3 and masked[row,-1]==4
    # Uniform 25-token logits yield exactly zero influence.
    assert np.array_equal(r.mli_from_logits(seq,np.zeros((78,151,25))),np.zeros(66,dtype=np.float32))
    distractor=np.zeros((78,151,25))
    distractor[12,r.POSITIONS[0],0]=np.log(25.)
    # A non-nucleotide vocabulary entry must participate in the denominator.
    assert np.isclose(r.mli_from_logits(seq,distractor)[0],.5*np.log(49./25.))
    assert np.allclose(r.symmetric_mli(np.full(12,-2.),np.tile([-3.,-5.],(66,1))),2.)
    assert np.allclose(r.symmetric_mli(np.full(12,-4.),np.tile([-3.,-1.],(66,1))),-2.)
    # The selected-map readout excludes CLS and preserves the raw map scale.
    raw=np.arange(151*151,dtype=float).reshape(151,151)
    expected=np.array([(raw[r.POSITIONS[i],r.POSITIONS[j]]+raw[r.POSITIONS[j],r.POSITIONS[i]])/2 for i,j in r.PAIRS])
    assert np.allclose(r.ernie_attention_pairs(raw),expected)
    changed=raw.copy();changed[0,:]=1e9;changed[:,0]=1e9
    assert np.array_equal(r.ernie_attention_pairs(changed),r.ernie_attention_pairs(raw))
    prior_seq=list("A"*149);prior_seq[114]="G";prior_seq[115]="C";prior_seq[116]="U"
    prior=r.ernie_raw_prior_pairs("".join(prior_seq))
    assert np.isclose(prior[0],3.) and np.isclose(prior[1],.8)
    full_prior=r.ernie_input_prior("".join(prior_seq))
    assert np.isclose(full_prior[115,116],3.) and np.isclose(full_prior[115,117],.8)
    assert not full_prior[0,:].any() and not full_prior[:,150].any()
    x=r.conditional_matrix(np.stack([r.p12(seq)]*2),np.zeros((2,66)))
    assert x.shape==(2,114) and x.dtype==np.float32
    first=sum(r.POSITIONS[i]<=119 and r.POSITIONS[j]<=119 for i,j in r.PAIRS)
    last=sum(r.POSITIONS[i]>=133 and r.POSITIONS[j]>=133 for i,j in r.PAIRS)
    assert (first,last,66-first-last)==(10,21,35)
    return {"status":"DRAFT_FOR_REVIEW_NO_RUN","synthetic_array_assertions_executed":True,
        "real_dataset_opened":False,"model_imported":False,"weight_downloaded":False,
        "model_loaded":False,"forward_calls":0,"training_calls":0,"timing_experiment":False,
        "official_model_equivalence":"UNTESTED","resource_feasibility":"UNMEASURED",
        "checks":["151-token coordinates","78 single/double masks","66 signed symmetric MLI",
                  "25-token log-softmax","66 raw attention pairs","AU/CG/GU prior","114-column concatenation"]}


if __name__=="__main__":
    print(json.dumps(check(),ensure_ascii=False,indent=2))
