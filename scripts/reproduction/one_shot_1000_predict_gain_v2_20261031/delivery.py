"""Expanded candidate domain, unchanged R100 and a separately labelled family control."""
import collections
import time
import numpy as np
from .common import ROOT,V1,TAG,CFG,OUT,read,write,table,rows,data,derived,BASES,encoded,decode,sequence,candidate_id
from .geometry import Coverage,rank_weights,nearest
from .acquisition import Visible,sensitivity,error_risk

def uniform_q(count,excluded,seed):
    rng=np.random.default_rng(seed);selected=[];used=set(excluded)
    while len(selected)<count:
        key=''.join(BASES[int(i)] for i in rng.integers(0,4,size=12))
        if key not in used:used.add(key);selected.append(key)
    return selected

def expand_pool(d0,r100,submitted,folder):
    frozen=ROOT/'reports'/V1;plan=read(CFG/'frozen_plan.json');streams=plan['generation_seed_streams']
    old=read(frozen/'P_sources.json');family=rows(frozen/'coverage_families.csv')
    write(folder/'v1_complete_pool_provenance.json',old)
    excluded=set(d0)|set(r100)|set(submitted);sources={}
    def include(key,source):
        if key not in excluded:sources.setdefault(key,[]).append(source)
    for key in old:include(key,'v1_complete_legal_P')
    sampled=uniform_q(100000,excluded,streams['Q100000'])
    for key in sampled:include(key,'Q_uniform_100000')
    rng=np.random.default_rng(streams['A1024_B32']);stratified=[]
    for a in range(1024):
        prefix=''.join(BASES[(a>>(2*k))&3] for k in range(4,-1,-1))
        for b in rng.choice(16384,32,replace=False):
            suffix=''.join(BASES[(int(b)>>(2*k))&3] for k in range(6,-1,-1))
            key=prefix+suffix;stratified.append(key);include(key,'A1024_each_B32_before_Q_filter')
    forced=sorted({r['code'] for r in family});assert len(forced)==174 and not set(forced)&excluded
    for key in forced:include(key,'original_174_family_members')
    reference=uniform_q(8192,excluded,streams['UQ8192']);keys=sorted(sources)
    write(folder/'P2_sources.json',sources);write(folder/'P2_keys.json',keys);write(folder/'UQ8192.json',reference)
    write(folder/'source_draws.json',{'Q100000':sampled,'A1024_B32_unfiltered':stratified,'family174':forced})
    write(folder/'pool_counts.json',{'v1_P':len(old),'Q_uniform':len(sampled),'A_stratified_proposals':len(stratified),
          'family_unique':len(forced),'P2_unique':len(keys),'UQ_size':len(reference),'UQ_P2_natural_overlap':len(set(reference)&set(keys)),
          'excluded_D0':len(d0),'excluded_R':len(r100),'excluded_actual_submissions':len(submitted)})
    return keys,reference,sources,forced

def execute(runtime):
    frame,d0,code_array,x,y,digest=data();ids=np.asarray([r['candidate_id'] for r in frame]);plan=read(CFG/'frozen_plan.json')
    decision=read(OUT/'confirmation_decision.json');method=decision['adopted_method']
    v1=ROOT/'reports'/V1;r100=read(v1/'R100_frozen.json')['draw_order']
    excluded=read(CFG/'submission_registry.json')['excluded_codes'];assert not set(r100)&set(excluded)
    folder=OUT/'generation';folder.mkdir(exist_ok=False)
    keys,reference,sources,forced=expand_pool(d0,r100,excluded,folder)
    array=encoded(keys);ref=encoded(reference);pool_ids=np.asarray([candidate_id(k) for k in keys]);ref_ids=np.asarray([candidate_id(k) for k in reference])
    model=runtime.fit(code_array,y,ids,20261030,folder/'D0_context')
    prediction=model.predict(array,pool_ids,'P2_all');lookup=dict(zip(keys,map(float,prediction)))
    weights=None;denominator=None;geometry=None
    if method in ['D','V','E']:
        view=Visible(code_array,y,ids,array,pool_ids,ref,ref_ids)
        if method=='D':risk=np.zeros(8192,dtype=np.float64)
        elif method=='V':risk=sensitivity(runtime,view,20261030,2004,folder/'V_contexts')
        else:risk=error_risk(runtime,view,20261030,2004,model,folder/'E_contexts')
        weights,denominator=rank_weights(risk)
        np.savez_compressed(folder/'selection_weights.npz',risk=risk,numerator=weights,denominator=np.array(denominator),reference_codes=ref)
        geometry=Coverage(array,ref,code_array,folder/'P2_UQ_distances.uint8')
        main_indices,trace=geometry.select(900,weights,progress=lambda a,b:write(OUT/'progress.json',{'stage':'candidate_main_geometry','step':a,'budget':b,'time_unix':time.time()}))
        main=[keys[i] for i in main_indices];write(folder/'main_trace.json',trace)
        forced_indices=[keys.index(key) for key in forced]
        control_indices,trace=geometry.select(726,weights,initial=forced_indices,progress=lambda a,b:write(OUT/'progress.json',{'stage':'family_control_geometry','step':a,'budget':b,'time_unix':time.time()}))
        control=[keys[i] for i in control_indices];write(folder/'family_control_trace.json',trace)
    elif method=='G':
        order=np.lexsort((np.arange(len(keys)),prediction));main=[keys[i] for i in order[:900]]
        control=forced+[keys[i] for i in order if keys[i] not in set(forced)][:726]
    else:
        main=uniform_q(900,set(d0)|set(r100)|set(excluded),plan['generation_seed_streams']['fallback_R900'])
        control=forced+uniform_q(726,set(d0)|set(r100)|set(excluded)|set(forced),plan['generation_seed_streams']['constraint_R726'])
    extras=sorted((set(main)|set(control)|set(r100))-set(lookup))
    if extras:lookup.update(zip(extras,map(float,model.predict(encoded(extras),[candidate_id(k) for k in extras],'selected_extras_and_R'))))
    write(folder/'selection.json',{'method':method,'main_nonR':main,'family_control_nonR':control,'R100':r100,'family174':forced,
          'selection_rule_same':True,'reference_UQ_not_R':True,'risk_weights_unchanged_for_control':True})
    write(folder/'all_predictions.json',lookup)
    reference_sequence=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
    table(folder/'P2_candidates.csv',({'code':key,'candidate_id':candidate_id(key),'sequence':sequence(key,reference_sequence),
          'sources':sources[key],'pred_gbsa':lookup[key]} for key in keys))
    export(main,r100,lookup,sources,'main',method)
    export(control,r100,lookup,sources,'family_control_NOT_FOR_MEASUREMENT',method)
    compare_lists(main,control,r100,d0,lookup)
    write(folder/'EXPORT_COMPLETE_PENDING_AUDIT.json',{'candidate_count':1000,'R_count':100,'adopted_method':method,'measurement_submissions':0})

def export(nonR,r100,prediction,sources,name,method):
    assert len(nonR)==len(set(nonR))==900 and not set(nonR)&set(r100)
    v1=ROOT/'reports'/V1;reference=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
    old={r['code']:r for r in rows(v1/'candidates_1000.csv')};pool_sources=read(v1/'P_sources.json');families=collections.defaultdict(list);mechanisms=collections.defaultdict(list)
    for row in rows(v1/'coverage_families.csv'):families[row['code']].append(row)
    for row in rows(v1/'mechanism_neighborhoods.csv'):
        key=row.get('code') or row.get('neighbor_code')
        if key:mechanisms[key].append(row)
    folder=OUT/name;folder.mkdir(exist_ok=False);keys=list(r100)+list(nonR)
    d0=read(OUT/'D0_keys.json');distance=nearest(encoded(keys),encoded(d0));known_a={k[:5] for k in d0};known_b={k[5:] for k in d0}
    records=[]
    for index,key in enumerate(keys):
        is_R=index<100;previous=old.get(key,{})
        records.append({'candidate_id':previous['candidate_id'] if is_R else candidate_id(key),'Sequence':sequence(key,reference),'gbsa':'','dock':'','length':149,
            'batch_id':TAG if name=='main' else TAG+'_family_control_NOT_FOR_MEASUREMENT','code':key,'A':key[:5],'B':key[5:],
            'exclusive_layer':'R' if is_R else 'TRAIN','R_external_holdout':is_R,
            'selection_method':'frozen_v1_R' if is_R else 'forced_original_family174' if name!='main' and index<274 else method,
            'selection_order':index+1,'pred_gbsa':prediction[key],'nearest_D0_hamming':int(distance[index]),'A_seen_D0':key[:5] in known_a,'B_seen_D0':key[5:] in known_b,
            'sources':sources.get(key,['Q_uniform_fallback' if not is_R else 'frozen_v1_R100']),
            'v1_pool_source_records':pool_sources.get(key,[]),
            'v1_candidate_id':previous.get('candidate_id',''),'v1_exclusive_layer':previous.get('exclusive_layer',''),
            'family_ids':sorted({r['family_id'] for r in families[key]}),'mechanism_annotations':mechanisms[key],
            'protocol_id':'PENDING_PROTOCOL','measurement_status':'pending','QC':'','failure_reason':'','job_id':'','conformation_id':'','calculation_seed':''})
    table(folder/'candidates_1000.csv',records)
    (folder/'candidates_1000.fasta').write_text(''.join(f'>{r["candidate_id"]}\n{r["Sequence"]}\n' for r in records),encoding='utf-8')
    stream=read(CFG/'frozen_plan.json')['generation_seed_streams']['measurement_order'];order=np.random.default_rng(stream).permutation(1000)
    table(folder/'measurement_order.csv',[{'submission_order':i+1,'candidate_id':records[j]['candidate_id'],'sequence':records[j]['Sequence'],
          'R_external_holdout':records[j]['R_external_holdout'],'batch_id':records[j]['batch_id']} for i,j in enumerate(order)])
    fields=['batch_id','candidate_id','sequence','gbsa','measurement_status','protocol_id','QC','failure_reason','job_id','conformation_id','calculation_seed','result_revision','supersedes_revision','revision_reason','R_external_holdout']
    template=[{k:(r['Sequence'] if k=='sequence' else 1 if k=='result_revision' else r.get(k,'')) for k in fields} for r in records]
    table(folder/'labels_return_template.csv',template,fields)
    write(folder/'R100_frozen.json',{'original_batch_id':V1,'current_batch_id':records[0]['batch_id'],'draw_order':r100,
          'rows':[{'candidate_id':r['candidate_id'],'sequence':r['Sequence']} for r in records[:100]],'training_excluded':True})
    table(folder/'family_annotations.csv',[dict(row,current_candidate_id=candidate_id(key)) for key in keys for row in families[key]],
          list(next(iter(rows(v1/'coverage_families.csv'))))+['current_candidate_id'])
    write(folder/'manifest.json',{'batch_id':records[0]['batch_id'],'n_candidates':1000,'n_train_candidates':900,'R_count':100,'protocol_id':'PENDING_PROTOCOL',
          'purpose':'PRIMARY_REVIEW_BATCH' if name=='main' else 'UNLABELLED_DIAGNOSTIC_NOT_FOR_MEASUREMENT','family_hard_quota':0 if name=='main' else 174,
          'protocol_binding':'UNBOUND_V2_SEPARATE_IDENTITY','real_measurement_authorization':False})

def compare_lists(main,control,r100,d0,predictions):
    old=rows(ROOT/'reports'/V1/'candidates_1000.csv');sets={'v1':{r['code'] for r in old},'v2_main':set(main)|set(r100),'family_control':set(control)|set(r100)}
    summaries=[]
    for name,keys in sets.items():
        train=sorted(keys-set(r100));distance=nearest(encoded(train),encoded(d0));old_predictions={r['code']:float(r['pred_gbsa']) for r in old}
        scores=np.asarray([predictions[k] if k in predictions else old_predictions[k] for k in train])
        summaries.append({'list':name,'total':len(keys),'train_candidates':len(train),'unique_A':len({k[:5] for k in train}),
              'unique_B':len({k[5:] for k in train}),'new_A':len({k[:5] for k in train}-{k[:5] for k in d0}),
              'distance_counts':dict(collections.Counter(map(int,distance))),'prediction_min':float(scores.min()),'prediction_mean':float(scores.mean()),'prediction_max':float(scores.max())})
    table(OUT/'unlabelled_list_comparison.csv',summaries)
    write(OUT/'list_overlap.json',{a+'__'+b:len(sets[a]&sets[b]) for a in sets for b in sets if a<b})
