"""Authorized current-data feature assembly and exact shared outer/inner indices."""
import time
import numpy as np
from .common import REPORT,frame,p12,write,plan


def main():
    from scripts.reproduction.rnafm_round9_20261025.common import outer_split,inner_splits
    from scripts.reproduction.refresh_features_20261021 import sequence_blocks
    from scipy.spatial.distance import cdist
    df=frame();seq=df.Sequence.tolist();t=time.perf_counter();base=p12(seq);p12_seconds=time.perf_counter()-t
    t=time.perf_counter();blocks,_=sequence_blocks(seq);block_seconds=time.perf_counter()-t
    folder=REPORT/'inputs';folder.mkdir(parents=True,exist_ok=False)
    np.save(folder/'P12.npy',base);np.save(folder/'PE.npy',np.concatenate([blocks[k] for k in 'PE'],1));np.save(folder/'PKE.npy',np.concatenate([blocks[k] for k in 'PKE'],1))
    assert base.shape==(2004,48)
    assert np.load(folder/'PE.npy').shape==(2004,1652) and np.load(folder/'PKE.npy').shape==(2004,1736)
    codes=base.reshape(2004,12,4).argmax(2)
    for phase,seeds in [('random',range(151001,151031)),('group',range(153001,153031))]:
        for seed in seeds:
            train,test=outer_split(seq,seed,'random' if phase=='random' else 'group')
            inner=inner_splits(seq,train,seed,'random' if phase=='random' else 'group')
            for a,b in inner:
                assert len(a)>=128 and not set(a)&set(b) and set(a)|set(b)==set(train)
                assert np.ptp(df.gbsa.iloc[a].to_numpy(float))>0 and np.ptp(df.gbsa.iloc[b].to_numpy(float))>0
            distance=np.rint(cdist(codes[test],codes[train],'hamming').min(1)*12).astype(int)
            if phase=='random':assert (len(train),len(test))==(1603,401)
            write(REPORT/'splits'/f'{seed}.json',{'seed':seed,'phase':phase,'train':train.tolist(),'test':test.tolist(),
                'inner':[{'train':a.tolist(),'validation':b.tolist()} for a,b in inner],
                'distance':distance.tolist(),'candidate_id':df.candidate_id.iloc[test].tolist()})
    write(folder/'feature_costs.json',{'P12_full_table_seconds':p12_seconds,'sequence_blocks_full_table_seconds':block_seconds,
          'cost_amortized_over_splits':False,'candidate_order':df.candidate_id.tolist()})
