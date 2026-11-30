"""Reconstruct the expanded domain independently from saved sampling streams."""
import itertools
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TAG='one_shot_1000_predict_gain_v2_20261031'
OUT=ROOT/'reports'/TAG
CFG=ROOT/'configs/experiments'/TAG

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))

def uniform_stream(count,excluded,seed):
    rng=np.random.default_rng(seed);blocked=set(excluded);result=[]
    while len(result)<count:
        proposals=rng.integers(0,4,size=(256,12))
        for proposal in proposals:
            key=''.join('ACGU'[int(b)] for b in proposal)
            if key in blocked:continue
            blocked.add(key);result.append(key)
            if len(result)==count:break
    return result

def main():
    assert (OUT/'delivery_receipt.json').exists()
    started=time.time();cpu=time.process_time();generation=OUT/'generation'
    plan=read(CFG/'frozen_plan.json');streams=plan['generation_seed_streams'];d0=set(read(OUT/'D0_keys.json'))
    r100=set(read(ROOT/'reports/one_shot_1000_design_v1_20261030/R100_frozen.json')['draw_order'])
    excluded=d0|r100|set(read(CFG/'submission_registry.json')['excluded_codes'])
    draws=read(generation/'source_draws.json');old=read(generation/'v1_complete_pool_provenance.json')
    assert old==read(ROOT/'reports/one_shot_1000_design_v1_20261030/P_sources.json')
    q=uniform_stream(100000,excluded,streams['Q100000']);assert q==draws['Q100000']
    rng=np.random.default_rng(streams['A1024_B32']);stratified=[];translation=str.maketrans('0123','ACGU')
    for letters in itertools.product('ACGU',repeat=5):
        prefix=''.join(letters);choices=rng.choice(16384,32,replace=False);assert len(set(choices))==32
        stratified.extend(prefix+np.base_repr(int(b),base=4).zfill(7).translate(translation) for b in choices)
    assert stratified==draws['A1024_B32_unfiltered']
    assert len(stratified)==32768 and len(set(k[:5] for k in stratified))==1024
    family=set(draws['family174']);assert len(family)==174 and not family&excluded
    components=[('v1_complete_legal_P',set(old)-excluded),('Q_uniform_100000',set(q)),
                ('A1024_each_B32_before_Q_filter',set(stratified)-excluded),('original_174_family_members',family)]
    union=set().union(*(members for _,members in components));actual=read(generation/'P2_sources.json');keys=read(generation/'P2_keys.json')
    assert keys==sorted(union) and set(actual)==union and not union&excluded
    for key,sources in actual.items():assert sources==[name for name,members in components if key in members]
    uq=uniform_stream(8192,excluded,streams['UQ8192']);assert uq==read(generation/'UQ8192.json')
    counts=read(generation/'pool_counts.json');assert counts['P2_unique']==len(union) and counts['UQ_P2_natural_overlap']==len(set(uq)&union)
    selection=read(generation/'selection.json')
    if selection['method']=='R':
        assert selection['main_nonR']==uniform_stream(900,excluded,streams['fallback_R900'])
        assert selection['family_control_nonR'][:174]==sorted(family)
        assert selection['family_control_nonR'][174:]==uniform_stream(726,excluded|family,streams['constraint_R726'])
    else:
        assert set(selection['main_nonR'])<=union and set(selection['family_control_nonR'])<=union
    receipt={'status':'PASS_INDEPENDENT_DOMAIN_RECONSTRUCTION','P2_unique':len(union),'Q_uniform_draws':100000,'A_stratified_proposals':32768,
             'A_types':1024,'family_members':174,'independent_UQ':8192,'R_excluded_from_selection_reference':True,
             'new_model_calls':0,'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu}
    (OUT/'candidate_domain_audit.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))

if __name__=='__main__':main()
