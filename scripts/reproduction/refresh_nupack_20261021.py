"""Fresh NUPACK calculations for the new scaffold; never reads old feature tables."""
from __future__ import annotations
import argparse,hashlib,json,multiprocessing as mp,time
from pathlib import Path
import numpy as np
import pandas as pd

def compute(item):
    i,seq,temp=item
    import nupack
    nupack.config.threads=1
    model=nupack.Model(material='rna',celsius=temp)
    p=nupack.pairs(strands=[seq],model=model).to_array()
    if p.shape!=(len(seq),len(seq)) or not np.isfinite(p).all():raise ValueError('Invalid NUPACK pair matrix')
    assert np.allclose(p.sum(axis=1),1,atol=1e-6)
    unpaired=np.diag(p).copy();paired=1-unpaired
    ent=-np.sum(p*np.log(np.maximum(p,1e-30)),axis=1)
    q=p.copy();np.fill_diagonal(q,0)
    dist=np.abs(np.arange(len(seq))[:,None]-np.arange(len(seq))[None,:])
    expected_dist=(q*dist).sum(axis=1)/np.maximum(paired,1e-10)
    mfe=nupack.mfe(strands=[seq],model=model)[0]
    row={'Sequence':seq,'nupack_full_mfe':float(mfe.energy),
         'nupack_mean_paired':float(paired.mean()),'nupack_entropy_mean':float(ent.mean()),
         'nupack_entropy_std':float(ent.std()),'nupack_long_range_mass':float((q*(dist>20)).sum()/2),
         'nupack_cross_design_block_mass':float(q[114:119,132:139].sum())}
    for k in range(len(seq)):
        row[f'nupack_unpaired_{k+1}']=float(unpaired[k]);row[f'nupack_entropy_{k+1}']=float(ent[k]);row[f'nupack_pair_distance_{k+1}']=float(expected_dist[k])
    pos=[114,115,116,117,118,132,133,134,135,136,137,138]
    for a,x in enumerate(pos):
        for z in pos[a+1:]:row[f'nupack_pair_{x+1}_{z+1}']=float(p[x,z])
    # These are independent local-strand MFE values, not historical Pre/Aft/Gap2.
    for a,b in [(105,125),(123,149)]:row[f'nupack_local_mfe_{a+1}_{b}']=float(nupack.mfe(strands=[seq[a:b]],model=model)[0].energy)
    own=str(mfe.structure)
    # Official utility supports the sequence's own MFE target.
    if i<8:
        official=float(nupack.defect(strands=[seq],structure=own,model=model))*len(seq)
        partner=np.arange(len(seq));stack=[]
        for k,c in enumerate(own):
            if c=='(':stack.append(k)
            elif c==')':j=stack.pop();partner[j]=k;partner[k]=j
        manual=float(len(seq)-p[np.arange(len(seq)),partner].sum())
        assert abs(manual-official)<1e-5
        row['_validation_abs_error']=abs(manual-official)
    return i,row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--celsius',type=float,default=30);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--output',required=True);ap.add_argument('--log-dir',required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parents[2];data=root/args.data;df=pd.read_csv(data);out=root/args.output;ck=root/args.log_dir;ck.mkdir(parents=True,exist_ok=True)
    active=json.loads((root/'data/active_dataset.json').read_text());assert hashlib.sha256(data.read_bytes()).hexdigest().upper()==active['sha256'].upper()
    identity={'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'celsius':args.celsius,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    fp=ck/'fingerprint.json'
    if fp.exists():assert json.loads(fp.read_text())==identity
    else:fp.write_text(json.dumps(identity,indent=2))
    tasks=[];rows={}
    for i,s in enumerate(df.Sequence):
        p=ck/f'row_{i}.json'
        if p.exists():rows[i]=json.loads(p.read_text())
        else:tasks.append((i,s,args.celsius))
    t=time.time()
    with mp.Pool(args.workers) as pool:
        for i,row in pool.imap_unordered(compute,tasks,chunksize=1):
            rows[i]=row;(ck/f'row_{i}.json').write_text(json.dumps(row))
            if len(rows)%50==0:print(f'NUPACK {len(rows)}/{len(df)} elapsed={time.time()-t:.1f}s',flush=True)
    result=pd.DataFrame([rows[i] for i in range(len(df))]);checks=result.pop('_validation_abs_error').dropna().tolist()
    assert len(checks)==8 and max(checks)<1e-5
    assert result.Sequence.tolist()==df.Sequence.tolist() and np.isfinite(result.iloc[:,1:].to_numpy()).all()
    result.to_csv(out,index=False)
    (out.parent/'nupack_validation.json').write_text(json.dumps({'celsius':args.celsius,'temperature_status':'provisional inherited 30C default pending user confirmation','official_own_mfe_checks':8,'max_error':max(checks),'rows':len(result),'n_features':len(result.columns)-1,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'no_WT_derived_features':True},indent=2))
    print('NUPACK complete',result.shape,flush=True)
if __name__=='__main__':main()
