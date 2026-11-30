"""Bounded deployment-cost RNA folds; input contains sequences and no labels."""
import argparse,json,time
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reports/rna_feature_adaptation_round16_20261027'
POSITIONS=[115,116,117,118,119,133,134,135,136,137,138,139]


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--destination',required=True);p.add_argument('--cached-raw',action='store_true');a=p.parse_args()
    request=json.loads(Path(a.request).read_text());seq=request['sequences'];folder=Path(a.destination);folder.mkdir(parents=True,exist_ok=False)
    import nupack
    nupack.config.threads=1;model=nupack.Model(material='rna',celsius=30)
    validation=json.loads((ROOT/'evidence/refresh_20261021/runs/refresh20261021_reference_features/reference_validation.json').read_text())
    refpartner=np.array(validation['reference_partner_0based_self_if_unpaired']);refdot=validation['reference_structure'];refenergy=validation['reference_mfe']
    rows=[];drows=[];calls={'pairs':0,'full_MFE':0,'local_MFE':0,'structure_probability':0};started=time.perf_counter()
    def charge(key):
        calls[key]+=1
        (folder/'call_ledger.json').write_text(json.dumps({'attempts':calls,'completed_sequences':len(rows)}),encoding='utf-8')
    for index,s in enumerate(seq):
        if a.cached_raw:
            raw=np.load(OUT/'raw_structure'/f'{index:04d}.npz');assert str(raw['Sequence'])==s
            matrix=raw['pairs'];dot=str(raw['dot']);energy=float(raw['mfe'])
        else:
            charge('pairs');matrix=nupack.pairs(strands=[s],model=model).to_array()
            charge('full_MFE');mfe=nupack.mfe(strands=[s],model=model)[0];dot=str(mfe.structure);energy=float(mfe.energy)
        np.savez_compressed(folder/f'{index:04d}.npz',pairs=matrix,dot=dot,mfe=energy,Sequence=s)
        u=np.diag(matrix);paired=1-u;q=matrix.copy();np.fill_diagonal(q,0)
        entropy=-(matrix*np.log(np.maximum(matrix,1e-30))).sum(1);distance=abs(np.arange(149)[:,None]-np.arange(149)[None,:])
        expected=(q*distance).sum(1)/np.maximum(paired,1e-10)
        row={'Sequence':s,'nupack_full_mfe':energy,'nupack_mean_paired':float(paired.mean()),'nupack_entropy_mean':float(entropy.mean()),'nupack_entropy_std':float(entropy.std()),'nupack_long_range_mass':float((q*(distance>20)).sum()/2),'nupack_cross_design_block_mass':float(q[114:119,132:139].sum())}
        for i in range(149):row.update({f'nupack_unpaired_{i+1}':float(u[i]),f'nupack_entropy_{i+1}':float(entropy[i]),f'nupack_pair_distance_{i+1}':float(expected[i])})
        for i,j in itertools.combinations(POSITIONS,2):row[f'nupack_pair_{i}_{j}']=float(matrix[i-1,j-1])
        for lo,hi in [(106,125),(124,149)]:
            charge('local_MFE');row[f'nupack_local_mfe_{lo}_{hi}']=float(nupack.mfe(strands=[s[lo-1:hi]],model=model)[0].energy)
        compatible=all(s[i]+s[j] in {'AU','UA','GC','CG','GU','UG'} for i,j in enumerate(refpartner) if j>i)
        probability=0.
        if compatible:
            charge('structure_probability');probability=float(nupack.structure_probability(strands=[s],structure=refdot,model=model))
        correct=matrix[np.arange(149),refpartner];defect=float(149-correct.sum())
        d={'Sequence':s,'ref_ensemble_defect':defect,'ref_ensemble_defect_fraction':defect/149,'ref_target_probability':probability,'ref_target_compatible':int(compatible),'ref_mfe_delta':energy-refenergy}
        for i in POSITIONS:d[f'ref_correctness_{i}']=float(correct[i-1])
        rows.append(row);drows.append(d)
        (folder/'call_ledger.json').write_text(json.dumps({'attempts':calls,'completed_sequences':index+1}),encoding='utf-8')
    pd.DataFrame(rows).to_csv(folder/'nupack.csv',index=False);pd.DataFrame(drows).to_csv(folder/'reference.csv',index=False)
    (folder/'complete.json').write_text(json.dumps({'status':'COMPLETE_LABEL_FREE_COST_COMPONENT','sequences':len(seq),'calls':calls,'wall_seconds':time.perf_counter()-started,'cached_raw':a.cached_raw,'nupack_version':str(getattr(nupack,'__version__','unavailable'))}),encoding='utf-8')


if __name__=='__main__':main()
