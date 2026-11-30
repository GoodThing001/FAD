"""CPU fixtures for decisions that change the frozen candidate list."""
import inspect
import time
from collections import Counter
import numpy as np
from .common import ROOT,OUT,EVIDENCE,POSITIONS,read,write,code,sequence,legal,features,singles,doubles,distance
from .rules import random_holdout,choose_anchors,add_anchor_doubles,select,ownership,double_parts,mechanism,Coverage
from .audit import audit_selection

def main():
    started=time.time();cpu=time.process_time();checks=[]
    d0=read(OUT/'D0.json');submitted=read(OUT/'submission_registry_snapshot.json')['excluded_codes'];ref=read(OUT/'prepared.json')['reference']['reference_sequence']
    k=next(iter(d0));assert code(sequence(k,ref))==k and legal(sequence(k,ref),ref)
    seq=list(sequence(k,ref));seq[0]='A' if seq[0]!='A' else 'C';assert not legal(''.join(seq),ref)
    assert features([k]).shape==(1,48) and features([k]).sum()==12
    assert len(set(singles(k)))==36 and len(set(doubles(k)))==594
    assert all(distance(k,z)==1 for z in singles(k)) and all(distance(k,z)==2 for z in doubles(k))
    checks+=['149nt_scaffold_12_positions_P12','36_singles_594_doubles']
    r=read(OUT/'R100_frozen.json')['draw_order'];assert random_holdout(set(d0)|set(submitted))[0]==r
    assert len(set(r))==100 and not set(r)&(set(d0)|set(submitted));checks.append('R_uniform_rejection_fixed_seed')
    pool=read(OUT/'P0_sources.json');pred={z:0. for z in set(d0)|set(pool)|set(r)}
    anchors,eligible=choose_anchors(d0,pred)
    assert len(anchors)==5 and all(row['gap']==0 and row['tier'] in [1,2] for row in anchors)
    assert all(not row['known_better_single_ids'] for row in anchors)
    # A synthetic parent prediction, not its measured negative gbsa, determines the gap.
    parent=anchors[0]['code'];changed=dict(pred);changed[parent]=10.
    _,elig=choose_anchors(d0,changed);row=next(v for v in elig if v['code']==parent)
    assert row['gap']==-10. and row['tier']==3
    checks+=['anchor_observed_single_exclusion_tiers_background_distance','prediction_vs_prediction_parent_gap']
    extension,_=add_anchor_doubles(pool,anchors,d0,submitted)
    pred.update({z:0. for z in extension})
    available=[z for z in doubles(parent) if z not in d0 and z not in submitted]
    directed_fixture=dict(pred)
    first=available[0];second=next(z for z in available if double_parts(parent,z)[0]!=double_parts(parent,first)[0])
    directed_fixture[first]=-2.;directed_fixture[second]=-1.
    mm=mechanism(anchors,d0,submitted,directed_fixture)
    assert [row['code'] for row in mm if row['anchor_index']==1 and row['role']=='directed_double']==[first,second]
    assert all(row['barrier_condition'] for row in mm if row['anchor_index']==1 and row['role']=='directed_double')
    altered=dict(directed_fixture);altered.update({z:10000. for z in available if z not in [first,second]})
    mm2=mechanism(anchors,d0,submitted,altered)
    assert [row['code'] for row in mm if row['anchor_index']==1 and row['role']=='random_double']==[row['code'] for row in mm2 if row['anchor_index']==1 and row['role']=='random_double']
    checks.append('directed_barrier_pair_diversity_random_not_score_matched')
    for variant in ['all_tied','varying_scores']:
        values=pred if variant=='all_tied' else {z:float(sum((i+1)*'ACGU'.index(b) for i,b in enumerate(z))) for z in pred}
        aa,_=choose_anchors(d0,values)
        pp=read(OUT/'P0_sources.json');new,_=add_anchor_doubles(pp,aa,d0,submitted)
        values.update({z:float(sum((i+1)*'ACGU'.index(b) for i,b in enumerate(z))) if variant!='all_tied' else 0. for z in new})
        ss=select(d0,pp,r,aa,values,submitted)
        independently=audit_selection(d0,pp,values,ss,aa,submitted)
        assert independently['unique_new']==1000 and ss['quotas']['C']==500-ss['quotas']['M']
        assert len({v['code'] for v in ss['mechanism'] if v['role']=='single'})<=180
        assert Counter(v['role'] for v in ss['mechanism'])=={'single':180,'directed_double':10,'random_double':10}
        assert all(len(v['single_codes'])==2 for v in ss['mechanism'] if 'double' in v['role'])
        assert sum(v['phase']=='base_seen150' for v in ss['coverage_trace'])==150
        assert sum(v['phase'].startswith('base_unseen150') for v in ss['coverage_trace'])==150
        checks.append('independent_full_selection_'+variant)
    sample=singles(parent)[:3];own=ownership(sample[:1],sample[:2],[{'code':z} for z in sample],{})
    assert own=={sample[0]:'R',sample[1]:'G',sample[2]:'M'};checks.append('R_G_M_priority_cross_layer_dedup')
    for target in [302,303]:
        cover=Coverage(d0,pool,r,[],[],pred);cover.select(target)
        assert len(cover.c)==target and cover.trace[-1]['kind']=='unseen_A_extra'
    checks.append('one_two_remaining_seats_extra_backgrounds')
    # Source API static parsing never loads a model or imports torch.
    import ast
    scorer=read(ROOT/'configs/experiments/tabpfn35_vs_tabicl_greedy_20261029/frozen_plan.json')['TabICL']
    tree=ast.parse((ROOT/scorer['source_path']/'src/tabicl/_sklearn/regressor.py').read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TabICLRegressor')
    names={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    assert {'fit','predict','_batch_forward','_load_model'}<=names.keys()
    assert any('def _resolve_device(' in p.read_text(encoding='utf-8') for p in (ROOT/scorer['source_path']/'src/tabicl/_sklearn').glob('*.py'))
    assert 'output_type' in [a.arg for a in names['predict'].args.args]
    checks.append('native_API_static_no_model_calls')
    write(EVIDENCE/'CPU_RULE_TESTS_PASS.json',{'status':'PASS_CPU_RULES','checks':checks,'model_calls':0,'synthetic_predictions_only':True,
        'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu})
    print('CPU rules PASS: '+str(len(checks))+' checks; model calls=0',flush=True)

if __name__=='__main__':main()
