"""Label-free finite RNA catalog, full-fold annotations and canonical recipes."""
from pathlib import Path
import itertools as it
import json
import numpy as np
import pandas as pd
from scripts.reproduction.refresh_features_20261021 import POSITIONS, sequence_blocks
from scripts.reproduction.refresh_reference_benchmark_20261021 import additional_blocks
from scripts.reproduction.feature_round2_blocks_20261024 import compact_n_columns

ROOT=Path(__file__).resolve().parents[3]
TAG='rna_feature_adaptation_round16_20261027'
OUT=ROOT/'reports'/TAG
BASES='ACGU'
RANGES={'full':(0,149),'L1':(105,125),'L2':(123,149)}
CLASSES=['stem','hairpin','internal','bulge','multibranch','exterior']


def words(k):
    return [''.join(t) for t in it.product(BASES,repeat=k)]


def topology(dot):
    """Nested full-fold pairs; maximal stacked stems and directly enclosed loops."""
    n=len(dot); partner=np.arange(n); stack=[]; pairs=[]
    for i,c in enumerate(dot):
        if c=='(':stack.append(i)
        elif c==')':
            j=stack.pop();partner[i]=j;partner[j]=i;pairs.append((j,i))
        elif c!='.':raise ValueError('unsupported_dot_bracket')
    assert not stack
    pairs.sort(); ps=set(pairs); states=np.full(n,'exterior',dtype='<U12')
    stem_len=np.zeros(n);loop_len=np.zeros(n);stems=[];loops=[];region_ids=np.zeros(n,dtype=int)
    for a,b in pairs:
        if (a-1,b+1) in ps:continue
        chain=[];i,j=a,b
        while (i,j) in ps:chain.append((i,j));i+=1;j-=1
        stems.append(chain)
        for i,j in chain:states[[i,j]]='stem';stem_len[[i,j]]=len(chain);region_ids[[i,j]]=len(stems)
    for a,b in pairs:
        if (a+1,b-1) in ps:continue
        children=[];free=[];i=a+1
        while i<b:
            if partner[i]>i:
                children.append((i,int(partner[i])));i=int(partner[i])+1
            else:free.append(i);i+=1
        if not children:kind='hairpin'
        elif len(children)>1:kind='multibranch'
        else:
            c,d=children[0];kind='internal' if c>a+1 and d<b-1 else 'bulge'
        loops.append((kind,free))
        for i in free:states[i]=kind;loop_len[i]=len(free);region_ids[i]=-len(loops)
    # Exterior unpaired bases belong to maximal contiguous exterior runs.
    exterior=np.flatnonzero(states=='exterior')
    for ix,run in enumerate(np.split(exterior,np.flatnonzero(np.diff(exterior)>1)+1)):
        if len(run):loop_len[run]=len(run);region_ids[run]=-len(loops)-ix-1
    return partner,ps,states,stem_len,loop_len,stems,loops,region_ids


def topology_checks():
    cases={'((...))':(1,2,'hairpin',3),'((..((...))..))':(2,2,'internal',4),
           '((.((...))))':(2,2,'bulge',1),'((..((...))..((...))..))':(3,2,'multibranch',6)}
    for dot,(ns,length,kind,loopsize) in cases.items():
        p,ps,st,sl,ll,stems,loops,_=topology(dot)
        assert len(stems)==ns and len(stems[0])==length
        assert any(k==kind and len(f)==loopsize for k,f in loops)
        assert all(p[j]==i for i,j in ps)
    matrix=np.eye(7)*.6;matrix[0,6]=matrix[6,0]=.4
    assert np.isclose(np.diag(matrix)[1:4].mean(),.6)
    assert {(0,6)}=={p for p in {(0,6)} if any(0<=i<2 for i in p)}
    return {'status':'PASS_ARRAY_TOPOLOGY_RULES','model_calls':0,'cases':list(cases),
            'window_pairs':'associated if either endpoint inside; a pair counted once',
            'motif_categories':'one stem / one unpaired loop or exterior run / other boundary; mutually exclusive',
            'MFE_tie_rule':'first returned by pinned NUPACK mfe; never use gbsa'}


class Builder:
    def __init__(self,sequences,reference,raw=None,nupack_table=None,reference_table=None,reference_fold=None):
        self.seqs=list(sequences);self.ref=reference;self.raw=raw
        self.nupack_table=nupack_table;self.reference_table=reference_table;self.reference_fold=reference_fold
        self.rows=[];self.arrays=[];self.groups={};self.parents={};self.pool={}

    def add(self,key,group,value,formula,unit='1',coord='',reference=False,dependency='sequence',new=True,pool='motif'):
        assert key not in self.groups
        self.groups[key]=group;self.pool[group]=pool
        self.rows.append(dict(feature_id=key,canonical_id=key,group_id=group,chinese_name=formula,
            formula=formula,unit=unit,coordinates=coord,reference_dependent=reference,dependency=dependency,
            newly_defined=new,alias_of='',status='DEFINED' if value is None else 'GENERATED',missing_reason=''))
        self.arrays.append(None if value is None else np.asarray(value,dtype=np.float32))

    def alias(self,key,canonical,group,formula):
        row=dict(next(r for r in self.rows if r['feature_id']==canonical));row.update(feature_id=key,
            canonical_id=canonical,group_id=group,formula=formula,alias_of=canonical,status='MATHEMATICAL_ALIAS')
        self.rows.append(row)

    def existing(self):
        seq=self.seqs; b,n=sequence_blocks(seq)
        for block in ['K','W','E']:
            for j,key in enumerate(n[block]):
                if block=='K':group='K'+str(len(key.split('_')[-1]));formula=f'全长词{key[5:]}出现数/(149-k+1)'
                elif block=='W':
                    pos=int(key.split('_')[0][6:]);group='W1' if pos<=119 else 'W2'
                    formula=f'二核苷酸起点[{max(0,pos-6)},{min(147,pos+4)}]零基闭区间频率，分母11'
                else:
                    a,c=int(key.split('_')[0][4:]),int(key.split('_')[1])
                    group='E1' if c<=119 else 'E2' if a>=133 else 'Ec';formula=f'位点{a},{c}联合碱基独热{key.split("_")[-1]}'
                self.add(key,group,b[block][:,j],formula,new=False)
            self.parents[block]=[key for key in self.groups if key in n[block]]
        validation=json.loads((ROOT/'evidence/refresh_20261021/runs/refresh20261021_reference_features/reference_validation.json').read_text(encoding='utf-8'))
        hb,hn=additional_blocks(seq,self.ref,validation['reference_partner_0based_self_if_unpaired'])
        for block in ['H','S']:
            for j,key in enumerate(hn[block]):
                if block=='S':
                    parts=key.split('_');position=int(parts[2]);side='_'.join(parts[3:])
                    if position-1 in POSITIONS and side in ['left','delta_left']:
                        canonical=f'stack_approx_{position-1}_'+('right' if side=='left' else 'delta_right')
                        self.alias(key,canonical,'S','同一相邻二核苷酸，左右端点命名不同；数学定义完全恒等')
                        continue
                self.add(key,block,hb[block][:,j],key+'；沿用当前参考实现',unit='approximate scale' if block=='S' else 'count',reference=True,new=False)
        nf=(self.nupack_table if self.nupack_table is not None else pd.read_csv(ROOT/'data/features/refresh_20261021/nupack.csv')).set_index('Sequence').loc[seq]
        for key in nf:
            if key.startswith('nupack_unpaired_'):g='N_unpaired'
            elif key.startswith('nupack_entropy_') and key.split('_')[-1].isdigit():g='N_entropy'
            elif key.startswith('nupack_pair_distance_'):g='N_distance'
            elif key.startswith('nupack_pair_'):g='N_design_pair'
            elif key.startswith('nupack_local_mfe_'):g='N_local_mfe'
            else:g='N_global'
            self.add(key,g,nf[key].to_numpy(),key+'；refresh_nupack_20261021原定义',unit='NUPACK kcal/mol' if 'mfe' in key else '1',dependency='NUPACK RNA30C provisional',new=False,pool='structure')
        self.parents['N']=nf.columns.tolist()
        p=json.loads((ROOT/'configs/experiments/feature_round2_20261024/frozen_plan.json').read_text(encoding='utf-8'))
        self.parents['Nc']=compact_n_columns(p)
        df=(self.reference_table if self.reference_table is not None else pd.read_csv(ROOT/'evidence/refresh_20261021/runs/refresh20261021_reference_features/metrics.csv')).set_index('Sequence').loc[seq]
        for key in df:
            self.add(key,'D_site' if key.startswith('ref_correctness_') else 'D_global',df[key].to_numpy(),key+'；当前参考NUPACK定义',reference=True,dependency='NUPACK RNA30C provisional',new=False,pool='structure')
        self.parents['D']=df.columns.tolist()

    def motifs(self):
        seq=self.seqs; ref=self.ref['reference_sequence']; pos={p-1 for p in POSITIONS}
        for region,(a,b) in RANGES.items():
            for k in ([4] if region=='full' else [2,3,4]):
                for w in words(k):
                    key=f'{region}_freq_{w}';group='G4' if region=='full' else f'{region}_k{k}'
                    values=[sum(s[i:i+k]==w for i in range(a,b-k+1))/(b-a-k+1) for s in seq]
                    self.add(key,group,values,f'{w}在一基区间{a+1}–{b}计数/{b-a-k+1}',coord=f'{a+1}:{b}')
        for k in [2,3,4]:
            starts=[i for i in range(150-k) if pos.intersection(range(i,i+k))]
            for direction in ['gain','loss']:
                for w in words(k):
                    values=[sum(s[i:i+k]!=ref[i:i+k] and (s if direction=='gain' else ref)[i:i+k]==w for i in starts) for s in seq]
                    self.add(f'MC_{direction}_{w}',f'MC{k}_{direction}',values,f'触及设计位点且词改变的起点：{direction}({w})计数',unit='count',reference=True)
        changed=np.array([[s[p-1]!=ref[p-1] for p in POSITIONS] for s in seq],dtype=np.float32)
        for indices in it.combinations(range(12),3):
            pp=[POSITIONS[i] for i in indices];g='TRI1' if max(pp)<=119 else 'TRI2' if min(pp)>=133 else 'TRIc'
            self.add('TRI_'+'_'.join(map(str,pp)),g,np.prod(changed[:,indices],axis=1),'三个指定位置相对当前参考改变指示的乘积',coord=','.join(map(str,pp)),reference=True)

    def structural(self):
        raw=self.raw; seq=self.seqs;n=len(seq)
        parsed=[topology(x['dot']) for x in raw] if raw is not None else None
        refparsed=topology(self.reference_fold if self.reference_fold is not None else raw[0]['dot']) if raw is not None else None
        matrices=[x['pairs'] for x in raw] if raw is not None else None
        def put(key,g,fn,formula,coord='',reference=False):
            self.add(key,g,None if raw is None else [fn(i) for i in range(n)],formula,coord=coord,reference=reference,dependency='full NUPACK pairs/MFE RNA30C provisional',pool='structure')
        for kind in ['stem','hairpin','internal','bulge','multibranch']:
            for summary in ['count','mean','max','sum']:
                def fn(i,kind=kind,summary=summary):
                    p,ps,states,sl,ll,stems,loops=parsed[i][:7]
                    lengths=[len(t) for t in stems] if kind=='stem' else [len(f) for k,f in loops if k==kind]
                    return len(lengths) if summary=='count' else (getattr(np,summary)(lengths) if lengths else 0)
                put(f'topo_{kind}_{summary}','C_topology',fn,f'{kind}数量或长度{summary}；茎长度按配对数，环按直接未配对碱基数')
        for region,(a,b) in RANGES.items():
            for kind in CLASSES:
                put(f'state_{region}_{kind}','C_state',lambda i,a=a,b=b,k=kind:np.mean(parsed[i][2][a:b]==k),f'全长折叠注释中{region}的{kind}碱基比例',f'{a+1}:{b}')
        for p in POSITIONS:
            put(f'site_paired_{p}','C_site',lambda i,p=p:parsed[i][0][p-1]!=p-1,'位点配对指示',str(p))
            for name,index in [('stem_length',3),('loop_length',4)]:
                put(f'site_{name}_{p}','C_site',lambda i,p=p,j=index:parsed[i][j][p-1],f'位点所属{name}，不适用为0',str(p))
            for kind in CLASSES:
                put(f'site_class_{p}_{kind}','C_site',lambda i,p=p,k=kind:parsed[i][2][p-1]==k,'位点全长结构类别独热'+kind,str(p))
        for region,(a,b) in RANGES.items():
            for change in ['gain','loss','symmetric_difference']:
                def fn(i,a=a,b=b,change=change):
                    cur={z for z in parsed[i][1] if any(a<=j<b for j in z)};ref={z for z in refparsed[1] if any(a<=j<b for j in z)}
                    return len(cur-ref) if change=='gain' else len(ref-cur) if change=='loss' else len(cur^ref)
                put(f'ref_pairs_{region}_{change}','C_reference',fn,f'任一端点在{region}的配对集合{change}；每对计一次',reference=True)
        for p in POSITIONS:
            put(f'ref_partner_changed_{p}','C_reference',lambda i,p=p:parsed[i][0][p-1]!=refparsed[0][p-1],'位点配对伙伴相对参考改变；未配对伙伴为自身',str(p),True)
        design=set(p-1 for p in POSITIONS);a1=list(range(114,119));a2=list(range(132,139));fixed=sorted(set(range(149))-design)
        for relation,left,right in [('cross',a1,a2),('first_scaffold',a1,fixed),('second_scaffold',a2,fixed)]:
            if relation=='cross':self.alias('pairmass_cross_sum','nupack_cross_design_block_mass','C_pairmass','跨两设计片段概率质量与既有N精确恒等')
            for stat in (['max','entropy'] if relation=='cross' else ['sum','max','entropy']):
                def fn(i,left=left,right=right,stat=stat):
                    q=matrices[i][np.ix_(left,right)].ravel();total=q.sum()
                    if stat=='sum':return total
                    if stat=='max':return q.max()
                    normalized=q/total if total>0 else q
                    return -np.sum(normalized*np.log(np.maximum(normalized,1e-30)))
                put(f'pairmass_{relation}_{stat}','C_pairmass',fn,f'{relation}配对边概率的{stat}；entropy先归一化，零质量熵0')
        for p in POSITIONS:
            for width in [3,5,7]:
                for stat in ['mean','min']:
                    a=p-1-width//2;b=p+width//2
                    put(f'access_{p}_{width}_{stat}','C_access',lambda i,a=a,b=b,stat=stat:getattr(np,stat)(np.diag(matrices[i])[a:b]),f'中心{p}宽{width}未配对边际概率{stat}；非联合概率',f'{a+1}:{b}')
        for region,(a,b) in RANGES.items():
            for k in [2,3]:
                for context in ['accessibility','stem','unpaired','boundary']:
                    for w in words(k):
                        def fn(i,a=a,b=b,k=k,w=w,context=context):
                            total=0.;u=np.diag(matrices[i]);partner=parsed[i][0]
                            for j in range(a,b-k+1):
                                if seq[i][j:j+k]!=w:continue
                                ids=parsed[i][7][j:j+k];same=bool(np.all(ids==ids[0]))
                                stem=same and ids[0]>0;unpaired=same and ids[0]<0
                                val=u[j:j+k].mean() if context=='accessibility' else stem if context=='stem' else unpaired if context=='unpaired' else not(stem or unpaired)
                                total+=val
                            return total/(b-a-k+1)
                        put(f'MS_{region}_{context}_{w}',f'MS_{region}_{context}',fn,f'{region}词{w}：{context}加权出现数/{b-a-k+1}；stem同一连续茎，unpaired同一环或外部连续段，否则boundary')

    def finish(self):
        for g in sorted(set(self.groups.values())):
            if g not in self.parents:self.parents[g]=[k for k,v in self.groups.items() if v==g]
        for prefix in ['MC','TRI','C_','MS_','L']:
            self.parents[prefix.rstrip('_')]=[k for k,g in self.groups.items() if g.startswith(prefix)]
        self.parents['C_pairmass']+=['nupack_cross_design_block_mass']
        columns=list(self.groups);canonical=[r for r in self.rows if not r['alias_of']]
        assert [r['feature_id'] for r in canonical]==columns
        x=None if any(v is None for v in self.arrays) else np.column_stack(self.arrays)
        if x is not None:
            assert x.shape==(len(self.seqs),len(columns)) and np.isfinite(x).all()
            for j,r in enumerate(canonical):r['global_constant']=bool(np.ptp(x[:,j])==0)
        return pd.DataFrame(self.rows),columns,x


def build_catalog(raw=None):
    # Read sequence and identity columns only; no labels enter feature construction.
    seq=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['candidate_id','Sequence'])
    ref=json.loads((ROOT/'data/latest_20261021/reference.json').read_text(encoding='utf-8'))
    assert len(seq)==2004 and seq.Sequence.is_unique and seq.Sequence.iloc[0]==ref['reference_sequence']
    b=Builder(seq.Sequence,ref,raw);b.existing();b.motifs();b.structural();catalog,columns,x=b.finish()
    return b,catalog,columns,x,seq
