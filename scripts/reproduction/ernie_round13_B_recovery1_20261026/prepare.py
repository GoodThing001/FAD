"""Build exact shared splits and existing label-free reference representations."""
from pathlib import Path
import argparse,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import REPORT,plan,write,stage_clock
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    with stage_clock('prepare'):
        import numpy as np,pandas as pd
        from scipy.spatial.distance import cdist
        from scripts.reproduction.rnafm_round9_20261025.common import outer_split
        from scripts.reproduction.tabicl_round10_20261025.common import p12
        from scripts.reproduction.refresh_features_20261021 import sequence_blocks
        frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv');assert len(frame)==2004 and frame.Sequence.str.len().eq(149).all()
        output=ROOT/a.log_dir;output.mkdir(parents=True,exist_ok=True)
        clock=time.perf_counter();compact=p12(frame.Sequence);p_seconds=time.perf_counter()-clock
        np.save(output/'P12.npy',compact)
        clock=time.perf_counter();blocks,_=sequence_blocks(frame.Sequence);seq_seconds=time.perf_counter()-clock
        np.save(output/'PE.npy',np.concatenate([blocks[k] for k in 'PE'],1));np.save(output/'PKE.npy',np.concatenate([blocks[k] for k in 'PKE'],1))
        assert compact.shape==(2004,48) and np.load(output/'PE.npy').shape==(2004,1652) and np.load(output/'PKE.npy').shape==(2004,1736)
        write(output/'feature_costs.json',{'p12_seconds':p_seconds,'existing_sequence_blocks_seconds':seq_seconds,'P12_columns':48,'PE_columns':1652,'PKE_columns':1736})
        codes=compact.reshape(2004,12,4).argmax(2)
        for phase in ['random','motif']:
            for seed in plan()[phase+'_seeds']:
                train,test=outer_split(frame.Sequence.tolist(),seed,phase)
                if phase=='random':assert (len(train),len(test))==(1603,401)
                else:assert set(frame.Sequence.iloc[train].str[114:119]).isdisjoint(frame.Sequence.iloc[test].str[114:119])
                distance=np.rint(cdist(codes[test],codes[train],'hamming').min(1)*12).astype(int)
                write(REPORT/'splits'/f'{seed}.json',{'seed':seed,'phase':phase,'train':train.tolist(),'test':test.tolist(),'min_train_hamming':distance.tolist()})
        pd.DataFrame([{'status':'COMPLETE','splits':60}]).to_csv(ROOT/a.output,index=False)
if __name__=='__main__':main()
