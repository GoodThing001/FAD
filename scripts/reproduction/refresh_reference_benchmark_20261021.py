"""Paired, new-reference feature addition experiment; frozen original recipes unchanged."""
from __future__ import annotations
import argparse,hashlib,itertools,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from joblib import Parallel,delayed
from sklearn.model_selection import train_test_split
from scripts.reproduction.refresh_benchmark_20261021 import load_data,fit_cell,atomic_json,digest

# Same approximate relative dinucleotide scale used in the historical hypothesis.
# Not an exact Turner thermodynamic table; never substitutes for NUPACK MFE.
STACK={'AA':-.93,'AU':-1.10,'AC':-1.44,'AG':-1.81,'UA':-1.33,'UU':-.93,'UC':-1.39,'UG':-1.45,'CA':-1.45,'CU':-1.39,'CC':-1.84,'CG':-2.17,'GA':-1.30,'GU':-1.39,'GC':-2.24,'GG':-1.84}

def additional_blocks(sequences,ref,partner):
    reference=ref['reference_sequence'];positions=ref['mutation_positions_1based'];h=[];s=[]
    hn=[f'hand_changed_{p}' for p in positions]+['hand_hamming','hand_cluster1_changes','hand_cluster2_changes','hand_transition_count','hand_transversion_count','hand_gc_at_design','hand_gc_delta','hand_both_clusters_changed','hand_reference_pairs_broken']
    sn=[f'stack_approx_{p}_{kind}' for p in positions for kind in ['left','right','delta_left','delta_right']]
    for seq in sequences:
        changed=[int(seq[p-1]!=reference[p-1]) for p in positions]
        transitions=sum(flag and reference[p-1]+seq[p-1] in {'AG','GA','CU','UC'} for flag,p in zip(changed,positions))
        gc=sum(seq[p-1] in 'GC' for p in positions);gcr=sum(reference[p-1] in 'GC' for p in positions)
        broken=sum(seq[i]+seq[j] not in {'AU','UA','GC','CG','GU','UG'} for i,j in enumerate(partner) if j>i)
        h.append(changed+[sum(changed),sum(changed[:5]),sum(changed[5:]),transitions,sum(changed)-transitions,gc,gc-gcr,int(any(changed[:5]) and any(changed[5:])),broken])
        row=[]
        for p in positions:
            i=p-1;left=STACK[seq[i-1:i+1]];right=STACK[seq[i:i+2]]
            row += [left,right,left-STACK[reference[i-1:i+1]],right-STACK[reference[i:i+2]]]
        s.append(row)
    return {'H':np.asarray(h,np.float32),'S':np.asarray(s,np.float32)},{'H':hn,'S':sn}

def recipes():
    additions=[''.join(c) for n in range(4) for c in itertools.combinations('HSD',n)]
    return [dict(model=m,features=base+z,selector='all',target='raw') for base in ['PKWE','PKWEN'] for z in additions for m in ['ET','XGB','SVR']]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--features',required=True);p.add_argument('--reference',required=True);p.add_argument('--reference-features',required=True);p.add_argument('--validation',required=True);p.add_argument('--recipes',default='');p.add_argument('--seeds',type=int,default=30);p.add_argument('--seed-start',type=int,default=21001);p.add_argument('--workers',type=int,default=2);p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=root/a.output;ck=root/a.log_dir;ck.mkdir(parents=True,exist_ok=True);cells=ck/'cells';cells.mkdir(exist_ok=True)
    df,blocks,names=load_data(a);ref=json.loads((root/a.reference).read_text(encoding='utf-8'));validation=json.loads((root/a.validation).read_text())
    assert digest(root/a.reference)==validation['reference_sha256'] and digest(root/a.reference_features)==validation['feature_sha256']
    assert digest(root/a.features)==validation['base_features_sha256']
    hb,hn=additional_blocks(df.Sequence,ref,validation['reference_partner_0based_self_if_unpaired']);blocks.update(hb);names.update(hn)
    f=pd.read_csv(root/a.reference_features);assert f.Sequence.is_unique and set(f.Sequence)==set(df.Sequence)
    f=f.set_index('Sequence').loc[df.Sequence];assert all(c.startswith('ref_') for c in f)
    blocks['D']=f.to_numpy(np.float32);names['D']=f.columns.tolist()
    rs=json.loads((root/a.recipes).read_text())['recipes'] if a.recipes else recipes()
    identity={'inputs':{k:digest(root/getattr(a,k.replace('-','_'))) for k in ['data','features','reference','reference-features','validation']},
              'sources':{name:digest(root/name) for name in ['scripts/reproduction/refresh_reference_benchmark_20261021.py','scripts/reproduction/refresh_benchmark_20261021.py','scripts/reproduction/refresh_features_20261021.py']},'recipes':rs,'seeds':list(range(a.seed_start,a.seed_start+a.seeds))}
    fp=ck/'fingerprint.json'
    if fp.exists():assert json.loads(fp.read_text())==identity,'Fingerprint mismatch'
    else:atomic_json(fp,identity)
    allrows=[];y=df.gbsa.to_numpy();ids=df.candidate_id.to_numpy()
    for seed in identity['seeds']:
        tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=seed);atomic_json(ck/f'split_{seed}.json',{'train':tr.tolist(),'test':te.tolist()})
        rows=Parallel(n_jobs=a.workers)(delayed(fit_cell)(r,blocks,names,y,ids,tr,te,seed,'random',cells) for r in rs)
        allrows+=rows;pd.DataFrame([{k:v for k,v in r.items() if k!='selected_features'} for r in allrows]).to_csv(out,index=False)
        atomic_json(ck/'progress.json',{'completed_seeds':len(allrows)//len(rs),'rows':len(allrows),'expected_rows':len(rs)*a.seeds})
        print(json.dumps({'reference_supplement_seed':seed,'rows':len(allrows),'expected':len(rs)*a.seeds}),flush=True)
    assert len(allrows)==len(rs)*a.seeds
if __name__=='__main__':main()
