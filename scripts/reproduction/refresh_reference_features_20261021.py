"""New-reference NUPACK diagnostics; standalone addition, no old-scaffold imports."""
from __future__ import annotations
import argparse,hashlib,json,multiprocessing as mp,time
from pathlib import Path
import numpy as np
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def partners(struct):
    out=list(range(len(struct)));stack=[]
    for i,c in enumerate(struct):
        if c=='(':stack.append(i)
        elif c==')':
            j=stack.pop();out[i]=j;out[j]=i
        elif c!='.':raise ValueError('Unexpected dot-bracket')
    assert not stack
    return out

def compute(task):
    i,s,reference,positions,struct,partner,temp,energy=task
    import nupack
    nupack.config.threads=1;model=nupack.Model(material='rna',celsius=temp)
    pp=nupack.pairs(strands=[s],model=model).to_array();n=len(s)
    assert pp.shape==(n,n) and np.isfinite(pp).all() and np.allclose(pp.sum(axis=1),1,atol=1e-6)
    correct=pp[np.arange(n),partner];ed=float(n-correct.sum())
    allowed={'AU','UA','GC','CG','GU','UG'}
    compatible=all(s[k]+s[j] in allowed for k,j in enumerate(partner) if j>k)
    # Noncanonical target pairs make the target structure impossible in this RNA model.
    # Other errors propagate; no exceptions are replaced with invented probabilities.
    probability=float(nupack.structure_probability(strands=[s],structure=struct,model=model)) if compatible else 0.
    assert 0<=probability<=1+1e-8 and -1e-8<=ed<=n+1e-8
    row={'Sequence':s,'ref_ensemble_defect':ed,'ref_ensemble_defect_fraction':ed/n,
         'ref_target_probability':probability,'ref_target_compatible':int(compatible),
         'ref_mfe_delta':energy}
    for p in positions:row[f'ref_correctness_{p}']=float(correct[p-1])
    check={}
    if i<8:
        own=str(nupack.mfe(strands=[s],model=model)[0].structure);op=partners(own)
        own_ed=float(n-pp[np.arange(n),op].sum());official=float(nupack.defect(strands=[s],structure=own,model=model))*n
        assert abs(own_ed-official)<1e-5;check['own_mfe_official_error']=abs(own_ed-official)
    if s==reference:
        official=float(nupack.defect(strands=[s],structure=struct,model=model))*n
        assert abs(ed-official)<1e-5;check['reference_target_official_error']=abs(ed-official)
    return i,{'features':row,'probability_status':'computed' if compatible else 'impossible_target_pair','checks':check}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--reference',required=True);p.add_argument('--base-features',required=True);p.add_argument('--celsius',type=float,default=30);p.add_argument('--workers',type=int,default=2);p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=root/a.output;ck=root/a.log_dir;ck.mkdir(parents=True,exist_ok=True)
    ref=json.loads((root/a.reference).read_text(encoding='utf-8'));reference=ref['reference_sequence'];positions=ref['mutation_positions_1based'];active=json.loads((root/'data/active_dataset.json').read_text())
    assert sha(root/a.data).upper()==active['sha256'].upper();assert sha(root/ref['source_document'])==ref['source_sha256']
    df=pd.read_csv(root/a.data);f=pd.read_csv(root/a.base_features).set_index('Sequence');assert set(f.index)==set(df.Sequence) and f.index.is_unique
    assert len(reference)==149 and len(positions)==12 and df.Sequence.iloc[0]==reference
    assert all(all(s[i]==reference[i] for i in range(149) if i+1 not in positions) for s in df.Sequence)
    import nupack
    nupack.config.threads=1;model=nupack.Model(material='rna',celsius=a.celsius);mfe=nupack.mfe(strands=[reference],model=model)[0];struct=str(mfe.structure);partner=partners(struct)
    identity={'data_sha256':sha(root/a.data),'reference_sha256':sha(root/a.reference),'document_sha256':ref['source_sha256'],
              'base_features_sha256':sha(root/a.base_features),'source_sha256':sha(__file__),'celsius':a.celsius,'reference_structure':struct,'reference_mfe':float(mfe.energy),'positions':positions}
    fp=ck/'fingerprint.json'
    if fp.exists():assert json.loads(fp.read_text())==identity
    else:fp.write_text(json.dumps(identity,indent=2))
    results={};tasks=[]
    for i,s in enumerate(df.Sequence):
        file=ck/f'row_{i}.json'
        if file.exists():results[i]=json.loads(file.read_text())
        else:tasks.append((i,s,reference,positions,struct,partner,a.celsius,float(f.loc[s,'nupack_full_mfe']-mfe.energy)))
    start=time.time()
    with mp.Pool(a.workers) as pool:
        for i,result in pool.imap_unordered(compute,tasks):
            results[i]=result;(ck/f'row_{i}.json').write_text(json.dumps(result))
            if len(results)%100==0:print(f'reference NUPACK {len(results)}/{len(df)} elapsed={time.time()-start:.1f}s',flush=True)
    result=pd.DataFrame([results[i]['features'] for i in range(len(df))]);assert result.Sequence.tolist()==df.Sequence.tolist() and np.isfinite(result.iloc[:,1:].to_numpy()).all()
    checks=[v for r in results.values() for v in r['checks'].values()];assert len(checks)==9 and max(checks)<1e-5
    result.to_csv(out,index=False)
    metadata={**identity,'feature_sha256':sha(out),'rows':len(result),'feature_columns':list(result.columns[1:]),'official_checks':len(checks),'max_official_error':max(checks),'reference_partner_0based_self_if_unpaired':partner,
              'probability_status_counts':pd.Series([r['probability_status'] for r in results.values()]).value_counts().to_dict(),'nupack_version':nupack.__version__,'temperature_status':'30C provisional; no new temperature supplied','no_old_data_or_reference_used':True}
    (out.parent/'reference_validation.json').write_text(json.dumps(metadata,indent=2));print('reference feature computation complete',result.shape,flush=True)
if __name__=='__main__':main()
