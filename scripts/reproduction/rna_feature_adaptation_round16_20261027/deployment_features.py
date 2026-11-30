"""Actual cold-path feature extraction for the frozen selected column IDs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .features import ROOT,OUT,Builder,POSITIONS,sequence_blocks,additional_blocks


def extract(sequences,ids,structure_folder=None):
    ref=json.loads((ROOT/'data/latest_20261021/reference.json').read_text(encoding='utf-8'))
    validation=json.loads((ROOT/'evidence/refresh_20261021/runs/refresh20261021_reference_features/reference_validation.json').read_text(encoding='utf-8'))
    ids=list(ids);seq=list(sequences)
    P=np.eye(4,dtype=np.float32)[np.array([['ACGU'.index(s[p-1]) for p in POSITIONS] for s in seq])].reshape(len(seq),48)
    pnames=[f'pos{p}_{b}' for p in POSITIONS for b in 'ACGU'];values={k:P[:,j] for j,k in enumerate(pnames)}
    extra=[k for k in ids if k not in values]
    if not extra:return P
    if structure_folder is not None:
        folder=Path(structure_folder);raw=[]
        for i,s in enumerate(seq):
            with np.load(folder/f'{i:04d}.npz') as z:
                assert str(z['Sequence'])==s;raw.append({'pairs':z['pairs'].copy(),'dot':str(z['dot'])})
        builder=Builder(seq,ref,raw,pd.read_csv(folder/'nupack.csv'),pd.read_csv(folder/'reference.csv'),validation['reference_structure'])
        builder.existing();builder.motifs();builder.structural();_,columns,x=builder.finish()
        values.update({k:x[:,j] for j,k in enumerate(columns)})
    else:
        blocks,names=sequence_blocks(seq)
        blocks2,names2=additional_blocks(seq,ref,validation['reference_partner_0based_self_if_unpaired'])
        blocks.update(blocks2);names.update(names2)
        for block in ['K','W','E','H','S']:
            values.update({k:blocks[block][:,j] for j,k in enumerate(names[block])})
        if any(k not in values for k in extra):
            builder=Builder(seq,ref);builder.motifs()
            values.update({k:v for k,v in zip(builder.groups,builder.arrays)})
    assert all(k in values for k in ids)
    result=np.column_stack([values[k] for k in ids]).astype(np.float32)
    assert result.shape==(len(seq),len(ids)) and np.isfinite(result).all();return result
