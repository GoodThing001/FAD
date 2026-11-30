"""Finite-pool, anchor, neighborhood and coverage selection for frozen v1.0."""
from collections import Counter, defaultdict
import numpy as np
from .common import BASES, POSITIONS, candidate_id, singles, doubles, distance

def random_holdout(excluded, n=100):
    rng = np.random.Generator(np.random.PCG64(2026103001)); result=[]; rejected=0
    while len(result)<n:
        key=''.join(BASES[int(i)] for i in rng.integers(0,4,size=12))
        if key in excluded or key in result: rejected+=1
        else: result.append(key)
    return result, rejected

def base_pool(d0, submitted):
    sources=defaultdict(list); excluded=Counter(); banned=set(d0)|set(submitted)
    for key,row in d0.items():
        for z in singles(key):
            if z in banned: excluded['single_D0' if z in d0 else 'single_submitted']+=1
            else: sources[z].append({'operator':'D0_single','parent_id':row['candidate_id'],'parent_code':key})
    for a in sorted({k[:5] for k in d0}):
        for b in sorted({k[5:] for k in d0}):
            z=a+b
            if z in banned: excluded['cross_D0' if z in d0 else 'cross_submitted']+=1
            else: sources[z].append({'operator':'observed_A_cross_B','A':a,'B':b})
    return dict(sources), dict(excluded)

def choose_anchors(d0, pred):
    ranked=sorted(d0,key=lambda k:(d0[k]['gbsa'],d0[k]['candidate_id']))
    top10=set(ranked[:int(np.ceil(.1*len(d0)))]); top20=ranked[:int(np.ceil(.2*len(d0)))]; eligible=[]
    for k in top20:
        known=[z for z in singles(k) if z in d0 and d0[z]['gbsa']<d0[k]['gbsa']]
        gap=min(pred[z] for z in singles(k))-pred[k]
        eligible.append({'code':k,'candidate_id':d0[k]['candidate_id'],'gbsa':d0[k]['gbsa'],'pred_gbsa':pred[k],
            'gap':gap,'top10':k in top10,'known_better_single_ids':[d0[z]['candidate_id'] for z in known],
            'tier':None if known else (1 if gap>=0 and k in top10 else 2 if gap>=0 else 3)})
    if sum(r['tier'] is not None for r in eligible)<5: raise ValueError('fewer_than_five_eligible_top20_anchors_requires_revision')
    selected=[]
    for tier in [1,2,3]:
        available=[r for r in eligible if r['tier']==tier]
        while available and len(selected)<5:
            def priority(row):
                k=row['code']; ds=[distance(k,r['code']) for r in selected]; md=min(ds) if ds else 12
                return ((-row['gap'],) if tier==3 else ())+(k[:5] in {r['code'][:5] for r in selected},md<3,-md,row['gbsa'],row['candidate_id'])
            row=min(available,key=priority); available.remove(row)
            md=min((distance(row['code'],r['code']) for r in selected),default=None)
            selected.append(dict(row,anchor_index=len(selected)+1,new_A_at_selection=row['code'][:5] not in {r['code'][:5] for r in selected},minimum_distance_at_selection=md))
    return selected, eligible

def add_anchor_doubles(sources, anchors, d0, submitted):
    extension=set(); excluded=Counter(); banned=set(d0)|set(submitted)
    for row in anchors:
        for z in doubles(row['code']):
            if z in banned: excluded['double_D0' if z in d0 else 'double_submitted']+=1
            else:
                if z not in sources: extension.add(z); sources[z]=[]
                sources[z].append({'operator':'anchor_double','anchor_index':row['anchor_index'],'parent_id':row['candidate_id'],'parent_code':row['code']})
    return sorted(extension),dict(excluded)

def double_parts(parent,z):
    changed=[i for i in range(12) if parent[i]!=z[i]]
    if len(changed)!=2: raise ValueError('not_distance_two')
    i,j=changed
    return (i,j), (parent[:i]+z[i]+parent[i+1:],parent[:j]+z[j]+parent[j+1:])

def mechanism(anchors, d0, submitted, pred):
    rows=[]
    for a in anchors:
        k=a['code']; idx=a['anchor_index']; valid=[z for z in doubles(k) if z not in d0 and z not in submitted]
        def barrier(z):
            _,ss=double_parts(k,z)
            return pred[ss[0]]>=pred[k] and pred[ss[1]]>=pred[k] and pred[z]<pred[k]
        directed=[];used_pairs=set()
        for preferred in [True,False]:
            available=sorted((z for z in valid if barrier(z)==preferred),key=lambda z:(pred[z],z))
            while available and len(directed)<2:
                different=[z for z in available if double_parts(k,z)[0] not in used_pairs]
                z=(different or available)[0]; available.remove(z);directed.append(z);used_pairs.add(double_parts(k,z)[0])
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026103003,idx])))
        remainder=sorted(set(valid)-set(directed))
        random=[remainder[int(i)] for i in rng.choice(len(remainder),size=2,replace=False)]
        for role,keys in [('single',singles(k)),('directed_double',directed),('random_double',random)]:
            for rank,z in enumerate(keys,1):
                changes=[i for i in range(12) if z[i]!=k[i]]; pair,ss=double_parts(k,z) if len(changes)==2 else (None,())
                rows.append({'anchor_index':idx,'parent_id':a['candidate_id'],'parent_code':k,'code':z,'role':role,'within_role_order':rank,
                    'changed_positions':[POSITIONS[i] for i in changes],'substitutions':[f'{k[i]}{POSITIONS[i]}{z[i]}' for i in changes],
                    'single_codes':list(ss),'barrier_condition':barrier(z) if pair else None,'pred_gbsa':pred[z],
                    'parent_pred_gbsa':pred[k],'existing_D0':z in d0,'existing_gbsa':d0[z]['gbsa'] if z in d0 else None})
    return rows

def ownership(r,g,m,d0):
    result={k:'R' for k in r}
    for k in g:
        if k not in result: result[k]='G'
    for row in m:
        k=row['code']
        if k not in d0 and k not in result: result[k]='M'
    return result

class Coverage:
    def __init__(self,d0,pool,r,g,mechanism_rows,pred):
        self.d0=d0; self.pool=set(pool); self.r=set(r); self.pred=pred
        self.owner=ownership(r,g,mechanism_rows,d0)
        self.covered=set(d0)|((set(g)|{row['code'] for row in mechanism_rows})-self.r)
        self.trace=[]; self.families=[]; self.claimed_A={}; self.family_steps=[]
        self.seen=sorted({k[:5] for k in d0}); self.old_bs={a:sorted(k[5:] for k in d0 if k[:5]==a) for a in self.seen}
        self.new_counts=Counter(k[:5] for k in self.covered-set(d0))
        self.current_bs={a:{k[5:] for k in self.covered if k[:5]==a} for a in self.seen}
        self.c=[]; self.rng=np.random.Generator(np.random.PCG64(2026103002))
        self.backgrounds={}; self.source_order=[];self.variants={};self.scheduled=Counter()
        eligible=[a for a in self.seen if len(self.old_bs[a])>=3]
        # Background draws use ACGU source order; tie permutation and variants follow.
        for a in eligible:
            bs=self.old_bs[a];chosen=[bs[int(self.rng.integers(len(bs)))]]
            while len(chosen)<3:
                chosen.append(min((b for b in bs if b not in chosen),key=lambda b:(-min(distance(b,q) for q in chosen),b)))
            self.backgrounds[a]=chosen
        self.source_order=[eligible[int(i)] for i in self.rng.permutation(len(eligible))]
        for a in self.source_order:
            variants=sorted({a[:i]+b+a[i+1:] for i in range(5) for b in BASES if b!=a[i]}-set(self.seen))
            self.variants[a]=[variants[int(i)] for i in self.rng.permutation(len(variants))]
        self.queue=[]; self.prepare_families(); self.selected_source_counts=Counter()
        # Cache distance to D0. Dynamic distances update only after a new B is added.
        self.seen_candidates={}
        for a in self.seen:
            candidates=sorted(k for k in self.pool-self.r-set(self.owner) if k[:5]==a)
            if not candidates: self.seen_candidates[a]={}; continue
            matrix=np.array([list(k[5:]) for k in candidates]); minima=np.full(len(candidates),8,dtype=np.int8)
            for b in self.old_bs[a]: minima=np.minimum(minima,(matrix!=np.array(list(b))).sum(axis=1))
            valid=(minima>=1)&(minima<=2)
            current=minima.copy()
            for b in self.current_bs[a]-set(self.old_bs[a]): current=np.minimum(current,(matrix!=np.array(list(b))).sum(axis=1))
            self.seen_candidates[a]={k:int(v) for k,v,ok in zip(candidates,current,valid) if ok}

    def prepare_families(self):
        # Round robin counts are counts of scheduled families, including priority completions.
        used=set(); order={a:i for i,a in enumerate(self.source_order)}
        while True:
            options=[a for a in self.source_order if any(v not in used for v in self.variants[a])]
            if not options: break
            a=min(options,key=lambda a:(self.scheduled[a],order[a]))
            v=next(v for v in self.variants[a] if v not in used); used.add(v); self.scheduled[a]+=1
            other=[q for q in self.source_order if v in self.variants[q]]
            keys=[v+b for b in self.backgrounds[a]]
            family={'family_id':f'F{len(self.queue)+1:04d}','source_A':a,'new_A':v,'backgrounds':list(self.backgrounds[a]),'codes':keys,'alternative_sources':other,
                'R_excluded':bool(set(keys)&self.r),'initial_GM_members':sorted(set(keys)&(self.covered-set(self.d0))), 'extra_backgrounds':[]}
            self.queue.append(family);self.claimed_A[v]=a
        self.schedule_trace=[{'source_A':f['source_A'],'new_A':f['new_A'],'family_id':f['family_id']} for f in self.queue]
        self.queue.sort(key=lambda f:(not bool(f['initial_GM_members']),int(f['family_id'][1:])))

    def add(self,k,kind,detail):
        if k in self.owner or k in self.d0 or k not in self.pool: raise ValueError('invalid_coverage_addition')
        self.owner[k]='C';self.c.append(k);self.covered.add(k);self.new_counts[k[:5]]+=1
        if k[:5] in self.current_bs:
            a=k[:5];self.current_bs[a].add(k[5:]);self.seen_candidates[a].pop(k,None)
            for z in self.seen_candidates[a]: self.seen_candidates[a][z]=min(self.seen_candidates[a][z],distance(z[5:],k[5:]))
        self.trace.append(dict(selection_order=len(self.trace)+1,code=k,kind=kind,**detail))

    def seen_one(self,phase):
        available=[a for a in self.seen if self.seen_candidates[a]]
        if not available: raise ValueError('seen_A_coverage_exhausted_requires_revision')
        a=min(available,key=lambda a:(self.new_counts[a],len(self.old_bs[a]),a)); candidates=self.seen_candidates[a]
        k=min(candidates,key=lambda k:(-candidates[k],self.pred[k],k))
        self.add(k,'seen_A',{'phase':phase,'A':a,'new_combinations_before':self.new_counts[a],'old_A_count':len(self.old_bs[a]),'minimum_B_distance_before':candidates[k]})

    def family_one(self,slots,phase):
        source_rank={a:i for i,a in enumerate(self.source_order)}
        variants_rank={a:{v:i for i,v in enumerate(self.variants[a])} for a in self.source_order}
        available=[f for f in self.queue if not f['R_excluded'] and f not in self.families]
        available.sort(key=lambda f:(not bool(f['initial_GM_members']),self.selected_source_counts[f['source_A']],source_rank[f['source_A']],variants_rank[f['source_A']][f['new_A']]))
        for family in available:
            missing=[k for k in family['codes'] if k not in self.covered]
            if len(missing)>slots: continue
            if not set(family['codes'])<=self.pool: raise ValueError('family_outside_finite_pool')
            self.families.append(family); self.selected_source_counts[family['source_A']]+=1
            for k in missing: self.add(k,'unseen_A_family',{'phase':phase,'family_id':family['family_id'],'source_A':family['source_A'],'new_A':family['new_A']})
            self.family_steps.append({'family_id':family['family_id'],'phase':phase,'C_added':len(missing),'slots_before':slots})
            if missing: return len(missing)
        return 0

    def extra_one(self,phase):
        for f in self.families:
            a=f['source_A']; v=f['new_A'];chosen=f['backgrounds']+f['extra_backgrounds']
            if len(chosen)>=5: continue
            candidates=[b for b in self.old_bs[a] if b not in chosen and v+b not in self.owner and v+b in self.pool]
            if not candidates: continue
            b=min(candidates,key=lambda b:(-min(distance(b,q) for q in chosen),b))
            f['extra_backgrounds'].append(b);self.add(v+b,'unseen_A_extra',{'phase':phase,'family_id':f['family_id'],'source_A':a,'new_A':v})
            return
        raise ValueError('extra_backgrounds_unavailable_requires_revision')

    def select(self,target):
        if target<300: raise ValueError('coverage_below_base300')
        for _ in range(150): self.seen_one('base_seen150')
        start=len(self.c)
        while len(self.c)-start<150:
            slots=150-(len(self.c)-start)
            if not self.family_one(slots,'base_unseen150'):
                if slots>2: raise ValueError('legal_unseen_families_insufficient_requires_revision')
                self.extra_one('base_unseen150_remainder')
        # Already scheduled families are complete; any saved gaps are completed first.
        for family in self.families:
            for k in family['codes']:
                if k not in self.covered and len(self.c)<target: self.add(k,'unseen_A_family',{'phase':'savings_complete','family_id':family['family_id']})
        turn='seen'
        while len(self.c)<target:
            slots=target-len(self.c)
            if turn=='seen': self.seen_one('savings_alternating');turn='unseen'
            else:
                if not self.family_one(slots,'savings_alternating'):
                    if slots>2: raise ValueError('legal_unseen_families_insufficient_requires_revision')
                    while len(self.c)<target: self.extra_one('savings_remainder')
                turn='seen'
        return self.c

def select(d0,pool,r,anchors,pred,submitted):
    m=mechanism(anchors,d0,submitted,pred)
    g=sorted(set(pool)-set(r),key=lambda k:(pred[k],k))[:400]
    owner=ownership(r,g,m,d0);m_count=Counter(owner.values())['M']
    coverage=Coverage(d0,pool,r,g,m,pred);c=coverage.select(500-m_count)
    assert len(coverage.owner)==1000 and len(c)==500-m_count
    order=list(r)+g+[k for k,v in owner.items() if v=='M']+c
    return {'R':list(r),'G':g,'M':[k for k,v in owner.items() if v=='M'],'C':c,'owner':coverage.owner,'selection_order':order,
        'mechanism':m,'coverage_trace':coverage.trace,'families':coverage.families,'family_schedule':coverage.schedule_trace,'family_steps':coverage.family_steps,
        'backgrounds':coverage.backgrounds,'source_order':coverage.source_order,'new_A_permutations':coverage.variants,
        'quotas':{'R':len(r),'G':len(g),'M':m_count,'C':len(c),'mechanism_savings':200-m_count}}
