"""One shared full pair matrix and first MFE fold per current sequence."""
import argparse,json,multiprocessing as mp,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
TAG='rna_feature_adaptation_round16_20261027';OUT=ROOT/'reports'/TAG


def compute(item):
    i,seq=item;import nupack
    nupack.config.threads=1;model=nupack.Model(material='rna',celsius=30)
    folder=OUT/'raw_structure';folder.mkdir(exist_ok=True)
    started=time.perf_counter();path=folder/f'{i:04d}.npz'
    assert not path.exists(),'existing_raw_result_not_overwritten'
    ledger=folder/f'{i:04d}.json'
    row={'index':i,'sequence':seq,'pairs_attempts':1,'mfe_attempts':0,'status':'RUNNING'}
    ledger.write_text(json.dumps(row),encoding='utf-8')
    p=nupack.pairs(strands=[seq],model=model).to_array()
    row['mfe_attempts']=1;ledger.write_text(json.dumps(row),encoding='utf-8')
    folded=nupack.mfe(strands=[seq],model=model)[0]
    assert p.shape==(149,149) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
    dot=str(folded.structure);assert len(dot)==149
    np.savez_compressed(path,pairs=p,dot=dot,mfe=float(folded.energy),Sequence=seq)
    row.update(status='COMPLETE_RAW_NO_LABELS',wall_seconds=time.perf_counter()-started)
    ledger.write_text(json.dumps(row),encoding='utf-8');return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    seq=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['Sequence']).Sequence.tolist()
    assert len(seq)==2004 and len(set(seq))==2004 and all(len(s)==149 for s in seq)
    rows=[];started=time.perf_counter()
    with mp.get_context('spawn').Pool(2) as pool:
        first=pool.map(compute,list(enumerate(seq[:2])))
        rows.extend(first)
        estimate=max(r['wall_seconds'] for r in first)*1002
        cap=2*estimate;deadline=time.perf_counter()+cap
        (OUT/'raw_time_budget.json').write_text(json.dumps({'measured_first_sequences':first,'conservative_estimate_seconds':estimate,'remaining_active_cap_seconds':cap,'rule':'2x maximum measured sequence cost times remaining parallel batches','stage_started_unix':time.time(),'deadline_unix':time.time()+cap}),encoding='utf-8')
        iterator=pool.imap_unordered(compute,enumerate(seq[2:],start=2),chunksize=1)
        for _ in range(2002):
            row=iterator.next(timeout=max(.01,deadline-time.perf_counter()))
            rows.append(row)
            if len(rows)%25==0:
                (OUT/'raw_progress.json').write_text(json.dumps({'completed':len(rows),'expected':2004,'wall_seconds':time.perf_counter()-started}),encoding='utf-8')
                print(len(rows),flush=True)
    pd.DataFrame(rows).to_csv(a.output,index=False)
    (OUT/'raw_structure_complete.json').write_text(json.dumps({'status':'COMPLETE_RAW_NO_LABELS','rows':len(rows),'pairs_calls':2004,'mfe_calls':2004,'wall_seconds':time.perf_counter()-started,'workers':2,'threads_per_worker':1,'nupack_material':'rna','celsius':30,'temperature_status':'provisional'}),encoding='utf-8')


if __name__=='__main__':main()
