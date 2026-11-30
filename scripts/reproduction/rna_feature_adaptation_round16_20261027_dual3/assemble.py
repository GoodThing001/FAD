"""Assemble actual sequence-only features from completed shared folds."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.features import OUT,build_catalog


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    started=time.perf_counter();raw=[]
    seq=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['Sequence']).Sequence.tolist()
    assert len(list((OUT/'raw_structure').glob('*.npz')))==2004
    old=pd.read_csv(ROOT/'data/features/refresh_20261021/nupack.csv').set_index('Sequence').loc[seq]
    maximum_unpaired_difference=0.
    for i,s in enumerate(seq):
        with np.load(OUT/'raw_structure'/f'{i:04d}.npz') as f:
            assert str(f['Sequence'])==s
            matrix=f['pairs'].copy()
            expected=old.iloc[i][[f'nupack_unpaired_{j}' for j in range(1,150)]].to_numpy(float)
            difference=float(np.max(abs(np.diag(matrix)-expected)))
            maximum_unpaired_difference=max(maximum_unpaired_difference,difference)
            assert difference<=1e-6
            assert np.isclose(float(f['mfe']),old.iloc[i]['nupack_full_mfe'],atol=1e-6,rtol=0)
            raw.append({'pairs':matrix,'dot':str(f['dot'])})
    b,c,columns,x,frame=build_catalog(raw)
    original=pd.read_csv(OUT/'feature_catalog.csv')
    assert c.feature_id.tolist()==original.feature_id.tolist()
    c.to_csv(OUT/'feature_catalog_generated.csv',index=False,encoding='utf-8-sig')
    pos=[115,116,117,118,119,133,134,135,136,137,138,139]
    codes=np.array([['ACGU'.index(s[p-1]) for p in pos] for s in seq])
    P=np.eye(4,dtype=np.float32)[codes].reshape(2004,48)
    np.savez_compressed(OUT/'features.npz',P=P,extra=x,feature_ids=np.array(columns),candidate_id=frame.candidate_id.to_numpy(dtype=str),codes=codes)
    status={'status':'COMPLETE_LABEL_FREE_FEATURES','rows':2004,'extra_columns':len(columns),'P_columns':48,
            'global_constant_columns':int(c.global_constant.fillna(False).sum()),
            'wall_seconds':time.perf_counter()-started,'labels_read':False,'full_folds_shared':True,
            'motif_categories':'same stem / same unpaired loop or exterior run / boundary',
            'max_existing_N_unpaired_difference':maximum_unpaired_difference}
    (OUT/'feature_assembly.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    pd.DataFrame([status]).to_csv(a.output,index=False)


if __name__=='__main__':main()
