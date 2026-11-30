"""Independent CPU recomputation from saved inputs, arrays and decision records."""
import csv
import itertools
import json
import time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from .common import ROOT,OUT,EVIDENCE,CFG,TAG,read,write

ABC='ACGU'
POS=[115,116,117,118,119,133,134,135,136,137,138,139]
def h(a,b):return sum(x!=y for x,y in zip(a,b))
def n1(k):
    out=[]
    for i in range(12):
        for b in ABC:
            if k[i]!=b:
                z=list(k);z[i]=b;out.append(''.join(z))
    return sorted(out)
def n2(k):
    out=[]
    for i,j in itertools.combinations(range(12),2):
        for x,y in itertools.product(ABC,repeat=2):
            if k[i]!=x and k[j]!=y:
                z=list(k);z[i]=x;z[j]=y;out.append(''.join(z))
    return sorted(out)
def two_singles(k,z):
    out=[]
    for i in range(12):
        if k[i]!=z[i]:
            a=list(k);a[i]=z[i];out.append(''.join(a))
    assert len(out)==2
    return out

def audit_selection(d0,pool,pred,selection,anchors,submitted):
    r=read(OUT/'R100_frozen.json')['draw_order'];rng=np.random.Generator(np.random.PCG64(2026103001));expected=[]
    while len(expected)<100:
        k=''.join(ABC[int(v)] for v in rng.integers(0,4,12))
        if k not in d0 and k not in submitted and k not in expected:expected.append(k)
    assert r==expected==selection['R'],'R_probability_sample'
    ranked=sorted(d0,key=lambda k:(d0[k]['gbsa'],d0[k]['candidate_id']));top10=set(ranked[:201]);candidates=[]
    for k in ranked[:401]:
        neighbors=n1(k)
        if any(z in d0 and d0[z]['gbsa']<d0[k]['gbsa'] for z in neighbors):continue
        gap=min(pred[z] for z in neighbors)-pred[k]
        candidates.append((k,gap,1 if gap>=0 and k in top10 else 2 if gap>=0 else 3))
    selected=[]
    for tier in [1,2,3]:
        rows=[v for v in candidates if v[2]==tier]
        while rows and len(selected)<5:
            priorities=[]
            for k,gap,t in rows:
                md=min((h(k,z) for z in selected),default=12)
                priorities.append(((tuple([-gap]) if t==3 else ())+(k[:5] in {z[:5] for z in selected},md<3,-md,d0[k]['gbsa'],d0[k]['candidate_id']),k))
            k=min(priorities)[1];selected.append(k);rows=[v for v in rows if v[0]!=k]
    assert selected==[a['code'] for a in anchors],'anchor_reselection'
    expected_mechanism=[]
    for index,k in enumerate(selected,1):
        rows=[z for z in n2(k) if z not in d0 and z not in submitted]
        def barrier(z):
            a,b=two_singles(k,z)
            return pred[a]>=pred[k] and pred[b]>=pred[k] and pred[z]<pred[k]
        directed=[];pairs=[]
        for condition in [True,False]:
            available=sorted([z for z in rows if barrier(z)==condition],key=lambda z:(pred[z],z))
            while len(directed)<2 and available:
                unused=[z for z in available if tuple(i for i in range(12) if z[i]!=k[i]) not in pairs]
                z=(unused or available)[0];directed.append(z);available.remove(z);pairs.append(tuple(i for i in range(12) if z[i]!=k[i]))
        remainder=sorted(set(rows)-set(directed));rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026103003,index])))
        random=[remainder[int(j)] for j in rng.choice(len(remainder),2,replace=False)]
        for role,keys in [('single',n1(k)),('directed_double',directed),('random_double',random)]:
            expected_mechanism.extend((index,role,z) for z in keys)
    assert expected_mechanism==[(v['anchor_index'],v['role'],v['code']) for v in selection['mechanism']],'mechanism_reselection'
    g=sorted(set(pool)-set(r),key=lambda k:(pred[k],k))[:400];assert g==selection['G'],'full_P_greedy'
    owner={k:'R' for k in r}
    for k in g:owner[k]='G'
    for _,_,k in expected_mechanism:
        if k not in d0 and k not in owner:owner[k]='M'
    assert [k for k,v in owner.items() if v=='M']==selection['M']
    covered=set(d0)|(set(owner)-set(r));seen=sorted({k[:5] for k in d0});old_bs={a:sorted(k[5:] for k in d0 if k[:5]==a) for a in seen}
    # Independently reproduce the frozen coverage RNG draw consumption.
    rng=np.random.Generator(np.random.PCG64(2026103002));backgrounds={}
    for a in seen:
        if len(old_bs[a])<3:continue
        bs=old_bs[a];chosen=[bs[int(rng.integers(len(bs)))]]
        for _ in range(2):chosen.append(sorted([b for b in bs if b not in chosen],key=lambda b:(-min(h(b,x) for x in chosen),b))[0])
        backgrounds[a]=chosen
    eligible=list(backgrounds);source_order=[eligible[int(i)] for i in rng.permutation(len(eligible))];variants={}
    for a in source_order:
        possible=sorted({a[:i]+b+a[i+1:] for i in range(5) for b in ABC if b!=a[i]}-set(seen))
        variants[a]=[possible[int(i)] for i in rng.permutation(len(possible))]
    assert backgrounds==selection['backgrounds'] and source_order==selection['source_order'] and variants==selection['new_A_permutations']
    schedule=[];claimed=set();counts=Counter();source_rank={a:i for i,a in enumerate(source_order)}
    while True:
        options=[a for a in source_order if any(v not in claimed for v in variants[a])]
        if not options:break
        a=min(options,key=lambda a:(counts[a],source_rank[a]));v=next(v for v in variants[a] if v not in claimed);claimed.add(v);counts[a]+=1
        schedule.append({'source_A':a,'new_A':v,'family_id':f'F{len(schedule)+1:04d}'})
    assert schedule==selection['family_schedule'],'multi_source_first_claim'
    queue=[]
    for f in schedule:
        a=f['source_A'];keys=[f['new_A']+b for b in backgrounds[a]]
        queue.append(dict(f,codes=keys,R_excluded=bool(set(keys)&set(r)),initial_GM_members=sorted(set(keys)&(covered-set(d0)))))
    selected_families=[];source_counts=Counter();extras=defaultdict(list);trace=selection['coverage_trace'];at=0
    variants_rank={a:{v:i for i,v in enumerate(variants[a])} for a in source_order}
    def accept(k,kind,phase):
        nonlocal at
        assert k not in owner and k not in d0 and k in pool,'coverage_novelty'
        event=trace[at];assert event['code']==k and event['kind']==kind and event['phase']==phase,('coverage_step',at,k,event)
        owner[k]='C';covered.add(k);at+=1
    # Array implementation independently updates distances to all selected B.
    available_seen={};minimum={}
    for a in seen:
        keys=sorted(k for k in set(pool)-set(owner) if k[:5]==a)
        mat=np.array([list(k[5:]) for k in keys]);dist=np.full(len(keys),8,dtype=int)
        for b in old_bs[a]:dist=np.minimum(dist,(mat!=np.array(list(b))).sum(1))
        keep=np.flatnonzero((dist==1)|(dist==2));keys=[keys[i] for i in keep];dist=dist[keep];mat=mat[keep]
        for b in {k[5:] for k in covered if k[:5]==a}-set(old_bs[a]):dist=np.minimum(dist,(mat!=np.array(list(b))).sum(1))
        available_seen[a]=keys;minimum[a]=dict(zip(keys,map(int,dist)))
    def seen_one(phase):
        current_counts=Counter(k[:5] for k in covered-set(d0));options=[a for a in seen if minimum[a]]
        a=sorted(options,key=lambda a:(current_counts[a],len(old_bs[a]),a))[0]
        k=sorted(minimum[a],key=lambda k:(-minimum[a][k],pred[k],k))[0];accept(k,'seen_A',phase);del minimum[a][k]
        for z in minimum[a]:minimum[a][z]=min(minimum[a][z],h(z[5:],k[5:]))
    def family_one(slots,phase):
        options=[f for f in queue if not f['R_excluded'] and f['family_id'] not in {q['family_id'] for q in selected_families}]
        options.sort(key=lambda f:(not bool(f['initial_GM_members']),source_counts[f['source_A']],source_rank[f['source_A']],variants_rank[f['source_A']][f['new_A']]))
        for f in options:
            missing=[k for k in f['codes'] if k not in covered]
            if len(missing)>slots:continue
            selected_families.append(f);source_counts[f['source_A']]+=1
            for k in missing:accept(k,'unseen_A_family',phase)
            if missing:return len(missing)
        return 0
    def extra_one(phase):
        for f in selected_families:
            a=f['source_A'];v=f['new_A'];chosen=backgrounds[a]+extras[f['family_id']]
            if len(chosen)>=5:continue
            bs=[b for b in old_bs[a] if b not in chosen and v+b not in owner and v+b in pool]
            if bs:
                b=sorted(bs,key=lambda b:(-min(h(b,x) for x in chosen),b))[0];extras[f['family_id']].append(b);accept(v+b,'unseen_A_extra',phase);return
        raise AssertionError('no_extra_background')
    for _ in range(150):seen_one('base_seen150')
    start=at
    while at-start<150:
        slots=150-(at-start)
        if not family_one(slots,'base_unseen150'):
            assert slots<=2;extra_one('base_unseen150_remainder')
    target=500-len(selection['M']);turn=0
    while at<target:
        if turn%2==0:seen_one('savings_alternating')
        elif not family_one(target-at,'savings_alternating'):
            assert target-at<=2
            while at<target:extra_one('savings_remainder')
        turn+=1
    assert at==len(trace)==target
    assert [row['code'] for row in trace]==selection['C']
    assert owner==selection['owner'] and len(owner)==1000
    assert [f['family_id'] for f in selected_families]==[f['family_id'] for f in selection['families']]
    for f in selection['families']:
        assert f['extra_backgrounds']==extras[f['family_id']]
        assert all(v in covered and v not in r for v in f['codes'])
    return {'anchors':5,'mechanism_relations':200,'coverage_steps':at,'families':len(selected_families),'unique_new':len(owner)}

def main():
    started=time.time();cpu=time.process_time();d0=read(OUT/'D0.json');submitted=read(OUT/'submission_registry_snapshot.json')['excluded_codes']
    pool=read(OUT/'P_sources.json');pred=read(OUT/'predictions.json');selection=read(OUT/'selection.json');anchors=read(OUT/'anchors.json');ref=read(OUT/'prepared.json')['reference']['reference_sequence']
    actual=list(csv.DictReader((ROOT/'data/latest_20261021/dataset.csv').open(encoding='utf-8-sig')))
    assert list(d0)==[''.join(row['Sequence'][p-1] for p in POS) for row in sorted(actual,key=lambda r:r['candidate_id'])]
    for row in actual:
        k=''.join(row['Sequence'][p-1] for p in POS)
        assert d0[k]['sequence']==row['Sequence'] and d0[k]['candidate_id']==row['candidate_id'] and d0[k]['gbsa']==float(row['gbsa'])
    expected_pool=defaultdict(list);banned=set(d0)|set(submitted)
    for k,row in d0.items():
        for z in n1(k):
            if z not in banned:expected_pool[z].append({'operator':'D0_single','parent_id':row['candidate_id'],'parent_code':k})
    for a,b in itertools.product(sorted({k[:5] for k in d0}),sorted({k[5:] for k in d0})):
        if a+b not in banned:expected_pool[a+b].append({'operator':'observed_A_cross_B','A':a,'B':b})
    p0=set(expected_pool)
    for a in anchors:
        for z in n2(a['code']):
            if z not in banned:expected_pool[z].append({'operator':'anchor_double','anchor_index':a['anchor_index'],'parent_id':a['candidate_id'],'parent_code':a['code']})
    assert dict(expected_pool)==pool,'full_pool_provenance'
    required=set(d0)|set(pool)|set(selection['R']);assert set(pred)==required
    baseline=np.load(OUT/'training_state_baseline.npz');baseline_meta=read(OUT/'training_state_baseline.json');queried=set();blocks=0;maxerr=0.
    groups={'D0':set(d0),'P0':p0-set(d0),'extension':set(pool)-p0-set(d0),'R':set(selection['R'])-set(pool)-set(d0)}
    for group in ['D0','P0','extension','R']:
        expected=sorted(groups[group]-queried);manifest=read(OUT/'blocks'/group/'manifest.json');assert manifest['pending_codes']==expected
        chunks=[expected[i:i+256] for i in range(0,len(expected),256)];assert len(chunks)==len(manifest['blocks'])
        for item,keys in zip(manifest['blocks'],chunks):
            folder=OUT/item['folder'];assert read(folder/'queries.json')['codes']==keys
            z=np.load(folder/'prediction.npz');inp=np.load(folder/'inputs.npz');x=np.zeros((len(keys),48),dtype=np.float32)
            for i,k in enumerate(keys):
                for j,b in enumerate(k):x[i,4*j+ABC.index(b)]=1
            assert np.array_equal(x,inp['X_query']) and inp['codes'].tolist()==keys
            assert z['raw_views'].shape==z['scaled_views'].shape==(8,len(keys))
            assert np.allclose(z['raw_views'],z['scaled_views']*z['target_scale']+z['target_mean'],atol=1e-5,rtol=1e-5)
            assert np.allclose(z['raw_views'].mean(0),z['prediction'],atol=1e-5,rtol=1e-5)
            maxerr=max(maxerr,float(abs(z['raw_views'].mean(0)-z['prediction']).max()))
            assert np.isfinite(z['prediction']).all()
            assert all(pred[k]==float(v) for k,v in zip(keys,z['prediction']))
            after=np.load(folder/'training_state_after.npz');assert baseline.files==after.files
            assert all(np.array_equal(baseline[k],after[k],equal_nan=True) for k in baseline.files)
            assert baseline_meta==read(folder/'training_state_after.json')
            observations=read(folder/'cost.json')['forward_observations'];assert len(observations)==8
            assert all(v['dtype']=='torch.float32' and not v['grad_enabled'] and not v['autocast'] for v in observations)
            assert not (queried&set(keys));queried.update(keys);blocks+=1
    assert queried==required
    z=np.load(OUT/'training_inputs.npz');expected_y=np.array([d0[k]['gbsa'] for k in d0]);assert np.array_equal(z['y_train'],expected_y)
    yy=expected_y.astype(np.float32).astype(np.float64);fit=read(OUT/'fitted_contract_actual.json')
    assert np.allclose(fit['mean'],[yy.mean()],atol=1e-12,rtol=1e-12) and np.allclose(fit['scale'],[yy.std()],atol=1e-12,rtol=1e-12)
    model=read(OUT/'model_identity_actual.json');scorer=read(CFG/'scorer.json');kwargs=model['kwargs']
    assert model['packages']==scorer['TabICL']['numeric_environment'] and model['parameter_dtypes']==['torch.float32']
    assert kwargs['n_estimators']==8 and kwargs['norm_methods']==['none','power'] and kwargs['feat_shuffle_method']=='latin' and kwargs['outlier_threshold']==4
    assert kwargs['random_state']==20261030 and not kwargs['use_amp'] and not kwargs['use_fa3'] and not kwargs['kv_cache']
    summary=audit_selection(d0,pool,pred,selection,anchors,submitted)
    rows=list(csv.DictReader((OUT/'candidates_1000.csv').open(encoding='utf-8-sig')));assert len(rows)==1000
    fasta=(OUT/'candidates_1000.fasta').read_text().splitlines();assert len(fasta)==2000
    old_matrix=np.array([list(k) for k in d0]);seen_a={k[:5] for k in d0};seen_b={k[5:] for k in d0}
    for i,row in enumerate(rows):
        k=row['code'];seq=row['sequence'];assert k==selection['selection_order'][i]
        assert len(seq)==149 and ''.join(seq[p-1] for p in POS)==k and all(seq[j]==ref[j] for j in range(149) if j+1 not in POS)
        assert k not in d0 and k not in submitted and row['gbsa']=='' and row['protocol_id']=='PENDING_PROTOCOL'
        assert row['exclusive_layer']==selection['owner'][k] and float(row['pred_gbsa'])==pred[k]
        assert fasta[2*i]=='>'+row['candidate_id'] and fasta[2*i+1]==seq
        assert int(row['nearest_D0_hamming'])==int((old_matrix!=np.array(list(k))).sum(1).min())
        assert (row['A_seen_D0']=='True')==(k[:5] in seen_a) and (row['B_seen_D0']=='True')==(k[5:] in seen_b)
    ids=[row['candidate_id'] for row in rows];assert len(set(ids))==1000
    order=list(csv.DictReader((OUT/'measurement_order.csv').open(encoding='utf-8-sig')));expected=np.random.Generator(np.random.PCG64(2026103004)).permutation(1000)
    assert [row['candidate_id'] for row in order]==[ids[int(i)] for i in expected]
    ledger=read(OUT/'call_ledger.json');assert ledger['predicts_attempted']==ledger['predicts_completed']==blocks<=480
    assert ledger['views_charged']==ledger['views_completed']==blocks*8<=3840
    assert ledger['model_loads_attempted']==ledger['contexts_attempted']==ledger['contexts_completed']==1
    write(EVIDENCE/'independent_review.json',dict(status='PASS_INDEPENDENT_CPU_RECOMPUTATION',**summary,pool_unique=len(pool),prediction_rows=len(pred),blocks=blocks,
        max_native_mean_absolute_difference=maxerr,tolerance={'atol':1e-5,'rtol':1e-5},model_calls_added=0,wall_seconds=time.time()-started,CPU_seconds=time.process_time()-cpu))
    print('Independent CPU recomputation PASS',flush=True)

if __name__=='__main__':main()
