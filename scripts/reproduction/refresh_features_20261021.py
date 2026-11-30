"""Scaffold-independent, label-free features for the 149nt dataset."""
from __future__ import annotations
import itertools
import numpy as np

BASES='ACGU'
POSITIONS=[115,116,117,118,119,133,134,135,136,137,138,139]

def sequence_blocks(sequences):
    seq=list(sequences)
    if not seq or any(len(s)!=149 or set(s)-set(BASES) for s in seq):
        raise ValueError('Expected validated 149nt RNA, no legacy coordinates')
    codes=np.array([[BASES.index(b) for b in s] for s in seq])
    one=np.eye(4,dtype=np.float32)[codes]
    blocks={'P':one.reshape(len(seq),-1)}
    names={'P':[f'pos{p+1}_{b}' for p in range(149) for b in BASES]}
    kmers=[''.join(t) for k in (1,2,3) for t in itertools.product(BASES,repeat=k)]
    blocks['K']=np.array([[sum(s[i:i+len(k)]==k for i in range(len(s)-len(k)+1))/(len(s)-len(k)+1) for k in kmers] for s in seq],dtype=np.float32)
    names['K']=[f'kmer_{k}' for k in kmers]
    dinucs=[''.join(t) for t in itertools.product(BASES,repeat=2)]
    blocks['W']=np.array([[sum(s[i:i+2]==d for i in range(max(0,p-6),min(147,p+4)+1))/len(range(max(0,p-6),min(147,p+4)+1)) for p in POSITIONS for d in dinucs] for s in seq],dtype=np.float32)
    names['W']=[f'window{p}_{d}' for p in POSITIONS for d in dinucs]
    pairs=list(itertools.combinations(POSITIONS,2))
    blocks['E']=np.array([np.eye(16,dtype=np.float32)[codes[:,p-1]*4+codes[:,q-1]] for p,q in pairs]).transpose(1,0,2).reshape(len(seq),-1)
    names['E']=[f'pair{p}_{q}_{a}{b}' for p,q in pairs for a in BASES for b in BASES]
    return blocks,names

def combine(blocks,names,key):
    return np.concatenate([blocks[k] for k in key],axis=1),sum([names[k] for k in key],[])

def feature_combinations(structure=False):
    keys='PKWEN' if structure else 'PKWE'
    return [''.join(c) for n in range(1,len(keys)+1) for c in itertools.combinations(keys,n)
            if not structure or 'N' in c]
