"""CPU-only data, registry, submissions and finite-pool preparation."""
import csv
import hashlib
import math
import time
from collections import Counter
import numpy as np
from .common import ROOT,CFG,OUT,EVIDENCE,TAG,POSITIONS,read,write,table,code,legal,features
from .rules import random_holdout,base_pool

def main():
    started=time.time();cpu=time.process_time()
    OUT.mkdir(parents=True,exist_ok=True);CFG.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.json').exists(): raise FileExistsError('preparation already exists; inspect saved inputs')
    active=read(ROOT/'data/active_dataset.json');reference=read(ROOT/'data/latest_20261021/reference.json')
    assert active['dataset_id']=='fad_latest_20261021'
    registry=list(csv.DictReader((ROOT/'data/registry.csv').open(encoding='utf-8-sig')))
    matched=[r for r in registry if r['dataset_id']==active['dataset_id']];assert len(matched)==1
    digest=hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()
    assert digest==active['sha256'].upper()==matched[0]['sha256'].upper()
    assert matched[0]['source_path']==active['path'] and not matched[0]['status'].startswith('retired')
    assert reference['mutation_positions_1based']==list(POSITIONS)
    ref=reference['reference_sequence'];d0={}
    source=list(csv.DictReader((ROOT/active['path']).open(encoding='utf-8-sig')))
    for row in sorted(source,key=lambda r:r['candidate_id']):
        seq=row['Sequence'];assert legal(seq,ref);key=code(seq);assert key not in d0
        d0[key]={'candidate_id':row['candidate_id'],'sequence':seq,'gbsa':float(row['gbsa'])}
    assert len(d0)==2004 and len({k[:5] for k in d0})==24 and len({k[5:] for k in d0})==1885
    assert np.isfinite([r['gbsa'] for r in d0.values()]).all()
    submissions={};records=[];ignored=Counter()
    for path in sorted((ROOT/'runs').glob('**/ledger.csv')):
        rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
        accepted=0
        for row in rows:
            seq=row.get('sequence','')
            if not legal(seq,ref): ignored['outside_current_domain']+=1;continue
            key=code(seq); submissions.setdefault(key,[]).append(str(path.relative_to(ROOT)));accepted+=1
        records.append({'path':str(path.relative_to(ROOT)),'rows':len(rows),'current_domain_rows':accepted})
    write(OUT/'submission_registry_snapshot.json',{'scope':'existing run ledger.csv registrations; historical 141nt entries are outside Q','files':records,'excluded_codes':submissions,'ignored':dict(ignored)})
    r,rejected=random_holdout(set(d0)|set(submissions));write(OUT/'R100_frozen.json',{'seed':2026103001,'algorithm':'PCG64; 12 independent uniform integers 0..3; rejection without replacement','draw_order':r,'rejected_proposals':rejected,'frozen_unix':time.time()})
    pool,excluded=base_pool(d0,submissions)
    write(OUT/'D0.json',d0);write(OUT/'P0_sources.json',pool)
    table(OUT/'D0.csv',[dict(code=k,**row) for k,row in d0.items()])
    np.savez_compressed(OUT/'training_inputs.npz',X_train=features(list(d0)),y_train=np.array([v['gbsa'] for v in d0.values()]),candidate_id=np.array([v['candidate_id'] for v in d0.values()]),codes=np.array(list(d0)))
    counts={'single_proposals':2004*36,'cross_proposals':24*1885,'P0_unique':len(pool),'excluded_occurrences':excluded,'P0_source_occurrences':sum(map(len,pool.values())),
        'P0_duplicate_occurrences':sum(map(len,pool.values()))-len(pool),'legal_Q_size':4**12-len(set(d0)|set(submissions)),
        'D0_blocks_upper':math.ceil(len(d0)/256),'P0_blocks':math.ceil(len(pool)/256),'extension_blocks_upper':12,'R_blocks_upper':1}
    assert sum(counts[k] for k in ['D0_blocks_upper','P0_blocks','extension_blocks_upper','R_blocks_upper'])<=480
    plan=read(ROOT/'configs/experiments/tabpfn35_vs_tabicl_greedy_20261029/frozen_plan.json')
    write(CFG/'scorer.json',{'dataset_id':active['dataset_id'],'data_sha256':digest,'TabICL':plan['TabICL'],'seed':20261030,'feature':'P12','positions_1based':list(POSITIONS),'width':48,'source_frozen_plan':'configs/experiments/tabpfn35_vs_tabicl_greedy_20261029/frozen_plan.json','tolerance':{'atol':1e-5,'rtol':1e-5}})
    write(CFG/'execution.json',{'name':TAG,'dataset_id':active['dataset_id'],'entrypoint':f'scripts/reproduction/{TAG}/entrypoint.py','arguments':{'protocol-id':'PENDING_PROTOCOL'},'supports_log_dir':True,'acceptance':{'expect_marker':'PARKED','expect_exit_code':3,'expected_rows':1}})
    write(OUT/'prepared.json',{'status':'CPU_PREPARED_NO_MODEL_CALLS','dataset_id':active['dataset_id'],'data_sha256':digest,'reference':reference,'counts':counts,'submitted_unique':len(submissions),'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu,'finished_unix':time.time()})
    print(counts,flush=True)

if __name__=='__main__': main()
