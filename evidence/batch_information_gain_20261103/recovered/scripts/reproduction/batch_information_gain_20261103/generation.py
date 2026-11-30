"""Conditional prospective export with the original isolated R100 identities."""
import csv
import time
import numpy as np
from .common import ROOT, OUT, CFG, TAG, POSITIONS, code_array, number, read, write, table, data
from .acquisition import represent, choose


def uniform(count, excluded, seed):
    rng = np.random.default_rng(seed); used = set(map(int, excluded)); result = []
    while len(result)<count:
        value = int(rng.integers(0, 4**12))
        if value not in used:
            result.append(value); used.add(value)
    return result


def make_rows(selected, R_rows, reference, predictions, method):
    assert len(selected)==len(set(selected))==900 and len(R_rows)==100
    rkeys = {number(r['code']) for r in R_rows}
    assert not set(selected)&rkeys
    result=[]
    for i, (key, old) in enumerate([(number(r['code']),r) for r in R_rows]+[(k,None) for k in selected]):
        bases = ''.join('ACGU'[int(x)] for x in code_array([key])[0])
        sequence = list(reference)
        for site, base in zip(POSITIONS,bases): sequence[site-1]=base
        sequence = ''.join(sequence)
        if old is not None: assert sequence==old['Sequence']
        result.append({'candidate_id':old['candidate_id'] if old else f'BIG_{key:08d}', 'Sequence':sequence,
              'gbsa':'','dock':'','length':149,'batch_id':TAG,'code':bases,'A':bases[:5],'B':bases[5:],
              'exclusive_layer':'R' if old else 'TRAIN','R_external_holdout':old is not None,
              'selection_method':'frozen_original_R100' if old else method, 'selection_order':i+1,
              'pred_gbsa':float(predictions[key]),'protocol_id':'PENDING_PROTOCOL','measurement_status':'pending',
              'QC':'','failure_reason':'','job_id':'','conformation_id':'','calculation_seed':''})
    return result


def generate(runtime, decision):
    assert decision['promote'] and read(OUT/'replay_independent_audit.json')['status']=='PASS'
    start,cpu=time.time(),time.process_time()
    frame, keys, y, digest=data();ids=np.array([r['candidate_id'] for r in frame])
    with (ROOT/'reports/one_shot_1000_predict_gain_v2_20261031/main/candidates_1000.csv').open(encoding='utf-8-sig',newline='') as h:
        R=[r for r in csv.DictReader(h) if r['exclusive_layer']=='R']
    excluded=set(map(int,keys))|{number(r['code']) for r in R}
    spec=read(CFG/'frozen_plan.json')['generation'];seed=spec['seed']
    pool=sorted(uniform(spec['pool_size'],excluded,seed))
    reference=sorted(uniform(spec['reference_size'],excluded,seed+1))
    folder=OUT/'generation';folder.mkdir(exist_ok=False)
    write(folder/'domain.json',{'pool':pool,'reference':reference,'R':[number(r['code']) for r in R],
                             'excluded_D0':keys,'seed':seed,'full_legal_domain':4**12})
    model=runtime.fit(code_array(keys),y,ids,20261030,folder/'context')
    queries=sorted(set(map(int,keys))|set(pool)|set(reference)|{number(r['code']) for r in R})
    p=model.predict(code_array(queries),np.array([f'Q_{k:08d}' for k in queries]),'acquisition')
    pred=dict(zip(queries,map(float,p)))
    L,U,T,C=represent(code_array(keys),code_array(pool),code_array(reference),np.array([pred[int(k)] for k in keys]),
                     np.array([pred[k] for k in pool]),np.array([pred[k] for k in reference]),y,seed,folder/'geometry')
    selected,trace=choose(decision['winner'],L,U,T,C,900,seed,np.array([pred[k] for k in pool]),runtime.ledger.tick)
    selected=[pool[i] for i in selected]
    write(folder/'selection.json',{'method':decision['winner'],'selected':selected,'trace':trace,'real_labels_used':0})
    original=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
    records=make_rows(selected,R,original,pred,decision['winner'])
    main=OUT/'main';main.mkdir(exist_ok=False)
    table(main/'candidates_1000.csv',records)
    (main/'candidates_1000.fasta').write_text(''.join(f'>{r["candidate_id"]}\n{r["Sequence"]}\n' for r in records),encoding='utf-8')
    table(main/'measurement_order.csv',[{'submission_order':i+1,'candidate_id':records[j]['candidate_id'],'sequence':records[j]['Sequence']}
           for i,j in enumerate(np.random.default_rng(seed+2).permutation(1000))])
    table(main/'labels_return_template.csv',[{'batch_id':TAG,'candidate_id':r['candidate_id'],'sequence':r['Sequence'],
          'gbsa':'','measurement_status':'pending','protocol_id':'PENDING_PROTOCOL','QC':'','failure_reason':'',
          'job_id':'','conformation_id':'','calculation_seed':'','result_revision':1,'supersedes_revision':'','revision_reason':''} for r in records])
    write(main/'R100_frozen.json',{'rows':[{'candidate_id':r['candidate_id'],'sequence':r['Sequence']} for r in records[:100]],'training_excluded':True})
    write(main/'manifest.json',{'batch_id':TAG,'count':1000,'training_count':900,'R_count':100,'selected_method':decision['winner'],
          'protocol_id':'PENDING_PROTOCOL','status':'PARKED','real_measurement_authorization':False,
          'intake_status':'NOT_ENABLED_FOR_THIS_NEW_BATCH','selection_evidence':'confirmation_decision.json',
          'scope':'prospective candidates; true incremental predictive gain unmeasured'})
    write(folder/'costs.json',{'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start})
    return records
