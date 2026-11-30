"""Read-only CPU audit against the frozen one-shot design and saved artifacts."""
import ast
import csv
import hashlib
import itertools
import json
import math
import time
import zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
TAG='one_shot_1000_design_v1_20261030'
OUT=ROOT/'reports'/TAG
DEST=Path(__file__).resolve().parent
POS=(115,116,117,118,119,133,134,135,136,137,138,139)
ABC='ACGU'
checks=[]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def check(name,ok,detail=None):checks.append({'check':name,'pass':bool(ok),'detail':detail})
def h(a,b):return sum(x!=y for x,y in zip(a,b))
def neighbors(k,n):
    output=[]
    for positions in itertools.combinations(range(len(k)),n):
        options=[[b for b in ABC if b!=k[i]] for i in positions]
        for values in itertools.product(*options):
            z=list(k)
            for i,b in zip(positions,values):z[i]=b
            output.append(''.join(z))
    return sorted(output)
def full(k,reference):
    z=list(reference)
    for i,b in zip(POS,k):z[i-1]=b
    return ''.join(z)
def cid(k):
    n=0
    for b in k:n=4*n+ABC.index(b)
    return f'OS1000_{n:08d}'
def p12(keys):
    x=np.zeros((len(keys),48),dtype=np.float32)
    for i,k in enumerate(keys):
        for j,b in enumerate(k):x[i,j*4+ABC.index(b)]=1
    return x
def signature(k,source):
    op=source['operator']
    if op=='D0_single':return (k,op,source['parent_code'],source['parent_id'])
    if op=='observed_A_cross_B':return(k,op,source['A'],source['B'])
    return(k,op,source['parent_code'],source['parent_id'],source['anchor_index'])

def main():
    started=time.time();cpu=time.process_time()
    active=read(ROOT/'data/active_dataset.json');registry=rows(ROOT/'data/registry.csv');record=next(r for r in registry if r['dataset_id']==active['dataset_id'])
    # Dataset identity is an explicit experiment contract, rather than a new audit fingerprint.
    sha=hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()
    check('active_dataset_registry',active['dataset_id']=='fad_latest_20261021' and active['sha256'].upper()==record['sha256'].upper()==sha)
    reference=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence'];source=sorted(rows(ROOT/active['path']),key=lambda r:r['candidate_id'])
    d0={''.join(r['Sequence'][i-1] for i in POS):r for r in source};old=set(d0)
    check('D0_2004_unique_149nt',len(d0)==2004 and all(r['Sequence']==full(k,reference) for k,r in d0.items()))
    saved_d0=read(OUT/'D0.json');check('D0_saved_input_values',list(saved_d0)==list(d0) and all(saved_d0[k]['gbsa']==float(r['gbsa']) and saved_d0[k]['candidate_id']==r['candidate_id'] and saved_d0[k]['sequence']==r['Sequence'] for k,r in d0.items()))
    pred=read(OUT/'predictions.json');selection=read(OUT/'selection.json');anchors=read(OUT/'anchors.json');pool=read(OUT/'P_sources.json')
    submitted=set(read(OUT/'submission_registry_snapshot.json')['excluded_codes']);banned=old|submitted
    rng=np.random.Generator(np.random.PCG64(2026103001));R=[];rejections=0
    while len(R)<100:
        k=''.join(ABC[int(v)] for v in rng.integers(0,4,size=12))
        if k in banned or k in R:rejections+=1
        else:R.append(k)
    frozen_r=read(OUT/'R100_frozen.json')
    check('R100_uniform_sample_reproduction',R==selection['R']==frozen_r['draw_order'] and rejections==frozen_r['rejected_proposals'])
    check('R_frozen_before_queries',frozen_r['frozen_unix']<read(OUT/'model_process_started.json')['observed_unix'])
    training=np.load(OUT/'training_inputs.npz');keys=list(d0)
    check('training_only_D0_no_R_no_dock',training['codes'].tolist()==keys and training['candidate_id'].tolist()==[d0[k]['candidate_id'] for k in keys] and np.array_equal(training['X_train'],p12(keys)) and np.array_equal(training['y_train'],np.array([float(d0[k]['gbsa']) for k in keys])) and not old&set(R))
    # Reconstruct all parent-source relations without the generation implementation.
    expected=Counter();p0=set();excluded=Counter()
    for k,r in d0.items():
        for z in neighbors(k,1):
            if z in banned:excluded['D0_single']+=1
            else:expected[(z,'D0_single',k,r['candidate_id'])]+=1;p0.add(z)
    for a,b in itertools.product(sorted({k[:5] for k in old}),sorted({k[5:] for k in old})):
        z=a+b
        if z in banned:excluded['observed_A_cross_B']+=1
        else:expected[(z,'observed_A_cross_B',a,b)]+=1;p0.add(z)
    saved_p0=read(OUT/'P0_sources.json');check('complete_P0_sources',Counter(signature(k,s) for k,ss in saved_p0.items() for s in ss)==expected)
    eligible=[];quality=sorted(old,key=lambda k:(float(d0[k]['gbsa']),d0[k]['candidate_id']))
    for k in quality[:401]:
        better=[z for z in neighbors(k,1) if z in old and float(d0[z]['gbsa'])<float(d0[k]['gbsa'])]
        gap=min(pred[z] for z in neighbors(k,1))-pred[k]
        if not better:eligible.append({'code':k,'gap':gap,'tier':1 if gap>=0 and k in quality[:201] else 2 if gap>=0 else 3})
    chosen=[]
    for tier in (1,2,3):
        options=[r for r in eligible if r['tier']==tier]
        while options and len(chosen)<5:
            def priority(r):
                k=r['code'];ds=[h(k,z['code']) for z in chosen];minimum=min(ds) if ds else 12
                return ((-r['gap'],) if tier==3 else ())+(k[:5] in {z['code'][:5] for z in chosen},minimum<3,-minimum,float(d0[k]['gbsa']),d0[k]['candidate_id'])
            best=min(options,key=priority);options.remove(best);chosen.append(best)
    check('five_anchor_priority_reselection',[r['code'] for r in chosen]==[a['code'] for a in anchors] and all(a['gap']==r['gap'] and a['tier']==r['tier'] for a,r in zip(anchors,chosen)))
    anchor_summary=[];mechanism=[]
    for number,a in enumerate(anchors,1):
        k=a['code'];n1=neighbors(k,1);n2=neighbors(k,2)
        for z in n2:
            if z in banned:excluded['anchor_double']+=1
            else:expected[(z,'anchor_double',k,d0[k]['candidate_id'],number)]+=1
        legal=[z for z in n2 if z not in banned]
        def part(z):
            return [k[:i]+z[i]+k[i+1:] for i in range(12) if k[i]!=z[i]]
        def barrier(z):return all(pred[s]>=pred[k] for s in part(z)) and pred[z]<pred[k]
        directed=[];used_pairs=set()
        for condition in (True,False):
            options=sorted([z for z in legal if barrier(z)==condition],key=lambda z:(pred[z],z))
            while options and len(directed)<2:
                unused=[z for z in options if tuple(i for i in range(12) if z[i]!=k[i]) not in used_pairs]
                z=(unused or options)[0];options.remove(z);directed.append(z);used_pairs.add(tuple(i for i in range(12) if z[i]!=k[i]))
        remaining=sorted(set(legal)-set(directed));rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026103003,number])))
        random=[remaining[int(i)] for i in rng.choice(len(remaining),size=2,replace=False)]
        mechanism.extend((number,role,z) for role,zz in [('single',n1),('directed_double',directed),('random_double',random)] for z in zz)
        actual=[m for m in selection['mechanism'] if m['anchor_index']==number]
        complete=sorted(m['code'] for m in actual if m['role']=='single')==n1
        check(f'anchor{number}_36_singles_2_directed_2_random',complete and [(m['role'],m['code']) for m in actual]==[(role,z) for idx,role,z in mechanism if idx==number])
        for m in actual:
            if m['role']!='single':check(f'anchor{number}_{m["role"]}_{m["within_role_order"]}_single_mapping',m['single_codes']==part(m['code']) and m['barrier_condition']==barrier(m['code']))
        anchor_summary.append({'anchor':number,'id':d0[k]['candidate_id'],'A':k[:5],'gap':a['gap'],'quality_rank':quality.index(k)+1,'single_count':36,'directed_barrier_count':sum(barrier(z) for z in directed),'random_count':2,'D0_single_count':len(set(n1)&old),'legal_double_neighbors':len(legal)})
    check('complete_P_source_relations',Counter(signature(k,s) for k,ss in pool.items() for s in ss)==expected)
    expected_p={item[0] for item in expected};check('complete_prediction_domain',set(pool)==expected_p and set(pred)==expected_p|old|set(R))
    G=sorted(expected_p-set(R),key=lambda z:(pred[z],z))[:400]
    check('G400_full_P_order',G==selection['G'])
    owner={k:'R' for k in R}
    for k in G:owner[k]='G'
    for _,_,k in mechanism:
        if k not in old and k not in owner:owner[k]='M'
    M=[k for k,layer in owner.items() if layer=='M'];check('R_G_M_exclusive_ownership',M==selection['M'])
    # Independent coverage implementation, using source counts and array distances.
    covered=old|(set(owner)-set(R));seen=sorted({k[:5] for k in old});bs={a:sorted(k[5:] for k in old if k[:5]==a) for a in seen}
    rng=np.random.Generator(np.random.PCG64(2026103002));backgrounds={}
    for a in seen:
        if len(bs[a])<3:continue
        selected=[bs[a][int(rng.integers(len(bs[a])))]]
        for _ in range(2):selected.append(min((b for b in bs[a] if b not in selected),key=lambda b:(-min(h(b,x) for x in selected),b)))
        backgrounds[a]=selected
    sources=list(backgrounds);order=[sources[int(i)] for i in rng.permutation(len(sources))];variants={}
    for a in order:
        vv=sorted(set(neighbors(a,1))-set(seen));variants[a]=[vv[int(i)] for i in rng.permutation(len(vv))]
    check('coverage_random_stream_backgrounds',backgrounds==selection['backgrounds'] and order==selection['source_order'] and variants==selection['new_A_permutations'])
    claimed=set();scheduled=Counter();queue=[];source_rank={a:i for i,a in enumerate(order)}
    while True:
        aa=[a for a in order if any(v not in claimed for v in variants[a])]
        if not aa:break
        a=min(aa,key=lambda a:(scheduled[a],source_rank[a]));v=next(v for v in variants[a] if v not in claimed);claimed.add(v);scheduled[a]+=1
        children=[v+b for b in backgrounds[a]]
        queue.append({'id':f'F{len(queue)+1:04d}','source':a,'new':v,'children':children,'R':bool(set(children)&set(R)),'GM':bool(set(children)&(covered-old))})
    check('family_first_source_schedule',[{'family_id':f['id'],'source_A':f['source'],'new_A':f['new']} for f in queue]==selection['family_schedule'])
    minima={};old_counts={a:len(bs[a]) for a in seen};current_new=Counter(k[:5] for k in covered-old)
    for a in seen:
        kk=sorted(k for k in expected_p-set(owner) if k[:5]==a);matrix=np.array([list(k[5:]) for k in kk]);d=np.full(len(kk),8,dtype=np.int8)
        for b in bs[a]:d=np.minimum(d,(matrix!=np.array(list(b))).sum(1))
        valid=(d==1)|(d==2)
        for b in {k[5:] for k in covered if k[:5]==a}-set(bs[a]):d=np.minimum(d,(matrix!=np.array(list(b))).sum(1))
        minima[a]={k:int(value) for k,value,ok in zip(kk,d,valid) if ok}
    expected_C=[];selected_families=[];actual_source_counts=Counter();extra=defaultdict(list);expected_kinds=[]
    def add(k,kind):
        if k in owner or k in old or k not in expected_p:raise ValueError('coverage not unique/novel/in P')
        owner[k]='C';covered.add(k);expected_C.append(k);current_new[k[:5]]+=1;expected_kinds.append(kind)
    def seen_one():
        a=min((a for a in seen if minima[a]),key=lambda a:(current_new[a],old_counts[a],a))
        k=min(minima[a],key=lambda k:(-minima[a][k],pred[k],k));add(k,'seen_A');del minima[a][k]
        for z in minima[a]:minima[a][z]=min(minima[a][z],h(z[5:],k[5:]))
    def family_one(slots):
        options=[f for f in queue if not f['R'] and f['id'] not in {q['id'] for q in selected_families}]
        options.sort(key=lambda f:(not f['GM'],actual_source_counts[f['source']],source_rank[f['source']],variants[f['source']].index(f['new'])))
        for f in options:
            missing=[k for k in f['children'] if k not in covered]
            if len(missing)>slots:continue
            selected_families.append(f);actual_source_counts[f['source']]+=1
            for k in missing:add(k,'unseen_A_family')
            if missing:return len(missing)
        return 0
    def extra_one():
        for f in selected_families:
            existing=backgrounds[f['source']]+extra[f['id']]
            if len(existing)>=5:continue
            options=[b for b in bs[f['source']] if b not in existing and f['new']+b not in owner and f['new']+b in expected_p]
            if options:
                b=min(options,key=lambda b:(-min(h(b,q) for q in existing),b));extra[f['id']].append(b);add(f['new']+b,'unseen_A_extra');return
        raise ValueError('extra backgrounds exhausted')
    for _ in range(150):seen_one()
    while len(expected_C)<300:
        slots=300-len(expected_C)
        if not family_one(slots):
            if slots>2:raise ValueError('base family shortage')
            extra_one()
    target=500-len(M);turn=0
    while len(expected_C)<target:
        if turn%2==0:seen_one()
        elif not family_one(target-len(expected_C)):
            if target-len(expected_C)>2:raise ValueError('savings family shortage')
            while len(expected_C)<target:extra_one()
        turn+=1
    check('all_coverage_steps_reselected',expected_C==selection['C'] and expected_kinds==[r['kind'] for r in selection['coverage_trace']])
    check('families_reselected',[f['id'] for f in selected_families]==[f['family_id'] for f in selection['families']])
    check('cross_layer_quota_1000',owner==selection['owner'] and Counter(owner.values())=={'R':100,'G':400,'M':167,'C':333} and len(owner)==1000 and len(M)+len(expected_C)==500)
    # Query arrays and every saved post-query training state.
    baseline=np.load(OUT/'training_state_baseline.npz');baseline_meta=read(OUT/'training_state_baseline.json');queried=set();block_counts={};max_mean_error=0.;prediction_wall=0.;prediction_cpu=0.;cuda_ms=0.
    group_sets={'D0':old,'P0':p0,'extension':expected_p-p0,'R':set(R)}
    for group,codes in group_sets.items():
        manifest=read(OUT/'blocks'/group/'manifest.json');pending=sorted(codes-queried);chunks=[pending[i:i+256] for i in range(0,len(pending),256)]
        check(group+'_block_manifest',pending==manifest['pending_codes'] and len(chunks)==len(manifest['blocks']))
        block_counts[group]=len(chunks)
        for b,kk in zip(manifest['blocks'],chunks):
            folder=OUT/b['folder'];inp=np.load(folder/'inputs.npz');z=np.load(folder/'prediction.npz');state=np.load(folder/'training_state_after.npz');c=read(folder/'cost.json')
            valid=read(folder/'queries.json')['codes']==kk and inp['codes'].tolist()==kk and np.array_equal(inp['X_query'],p12(kk)) and not queried&set(kk)
            valid=valid and np.isfinite(z['prediction']).all() and z['raw_views'].shape==(8,len(kk)) and np.allclose(z['raw_views'].mean(0),z['prediction'],atol=1e-5,rtol=1e-5)
            valid=valid and np.allclose(z['raw_views'],z['scaled_views']*z['target_scale']+z['target_mean'],atol=1e-5,rtol=1e-5) and all(float(v)==pred[k] for k,v in zip(kk,z['prediction']))
            valid=valid and baseline.files==state.files and all(np.array_equal(baseline[n],state[n],equal_nan=True) for n in baseline.files) and read(folder/'training_state_after.json')==baseline_meta
            valid=valid and c['views']==8 and all(v['dtype']=='torch.float32' and not v['grad_enabled'] and not v['autocast'] for v in c['forward_observations'])
            check('saved_block_'+group+'_'+folder.name,valid)
            max_mean_error=max(max_mean_error,float(abs(z['raw_views'].mean(0)-z['prediction']).max()));queried.update(kk)
            prediction_wall+=c['wall_seconds'];prediction_cpu+=c['CPU_seconds'];cuda_ms+=c['CUDA_ms']
    check('queries_complete_once',queried==set(pred))
    fit=read(OUT/'fitted_contract_actual.json');yy=training['y_train'].astype(np.float32).astype(np.float64)
    check('original_gbsa_target_scale',np.allclose(fit['mean'],[yy.mean()],atol=1e-12,rtol=1e-12) and np.allclose(fit['scale'],[yy.std()],atol=1e-12,rtol=1e-12))
    native=read(OUT/'model_identity_actual.json');frozen=read(ROOT/'configs/experiments/tabpfn35_vs_tabicl_greedy_20261029/frozen_plan.json')['TabICL'];kw=native['kwargs']
    check('saved_T_identity',native['source_commit']==frozen['source_commit'] and native['packages']==frozen['numeric_environment'] and native['version']=='2.2.0' and native['parameter_dtypes']==['torch.float32'] and all(kw[k]==v for k,v in frozen['inference_kwargs'].items()) and kw['n_estimators']==8 and kw['norm_methods']==['none','power'] and kw['feat_shuffle_method']=='latin' and kw['outlier_threshold']==4 and kw['random_state']==20261030 and not native['TF32'])
    ledger=read(OUT/'call_ledger.json');n=sum(block_counts.values())
    check('calls_from_blocks_and_ledger',n==ledger['predicts_attempted']==ledger['predicts_returned']==ledger['predicts_completed']<=480 and ledger['views_charged']==ledger['views_completed']==n*8<=3840 and ledger['model_loads_attempted']==ledger['model_loads_completed']==ledger['contexts_attempted']==ledger['contexts_completed']==1)
    costs=read(OUT/'model_stage_costs.json');p=[v for v in costs if v['stage']=='predict']
    check('stage_costs_against_saved_block_costs',len(p)==n and np.isclose(sum(v['wall_seconds'] for v in p),prediction_wall,atol=1e-9) and np.isclose(sum(v['CPU_seconds'] for v in p),prediction_cpu,atol=1e-9) and np.isclose(sum(v['CUDA_ms'] for v in p),cuda_ms,atol=1e-6))
    resource=read(OUT/'execution_resource_manifest.json');process=read(OUT/'process_costs.json');receipt=read(OUT/'delivery_receipt.json')
    check('resource_and_time_limits',process['resource_violation'] is None and np.isclose(process['finished_unix']-process['started_unix'],process['complete_tree_wall_seconds']) and process['finished_unix']<=resource['model_deadline_unix'] and receipt['finished_unix']<=resource['task_deadline_unix'] and process['peak_tree_RSS_GiB_sampled']<=24 and process['peak_model_NVML_GiB_sampled']<=resource['GPU_limit_GiB'] and resource['GPU_limit_GiB']==min(28,resource['free_GPU_GiB']-2,resource['total_GPU_GiB']))
    check('cost_missing_not_zero',process['complete_tree_CPU_seconds'] is None and process['resource_sampling_subprocess_CPU_seconds'] is None and np.isclose(process['known_CPU_subtotal_seconds'],process['runner_tree_CPU_seconds']+process['supervisor_self_CPU_seconds']))
    candidates=rows(OUT/'candidates_1000.csv');by_code={r['code']:r for r in candidates};ids={r['candidate_id'] for r in candidates}
    check('candidate_csv_id_sequence_flags',len(candidates)==len(by_code)==len(ids)==1000 and list(by_code)==R+G+M+expected_C and all(r['candidate_id']==cid(k) and r['sequence']==full(k,reference) and r['exclusive_layer']==owner[k] and (r['R_external_holdout']=='True')==(k in R) and r['gbsa']=='' and r['protocol_id']=='PENDING_PROTOCOL' and float(r['pred_gbsa'])==pred[k] for k,r in by_code.items()))
    fasta=(OUT/'candidates_1000.fasta').read_text().splitlines();check('FASTA_matches_CSV',fasta==list(itertools.chain.from_iterable(('>'+r['candidate_id'],r['sequence']) for r in candidates)))
    order=rows(OUT/'measurement_order.csv');rng=np.random.Generator(np.random.PCG64(2026103004));expected_ids=[candidates[int(i)]['candidate_id'] for i in rng.permutation(1000)]
    check('measurement_order_and_R_identity',[r['candidate_id'] for r in order]==expected_ids and all((r['R_external_holdout']=='True')==(r['candidate_id'] in {cid(k) for k in R}) for r in order))
    labels=rows(OUT/'labels_return_template.csv');check('label_template_R_and_blank_true_values',len(labels)==1000 and {r['candidate_id'] for r in labels}==ids and all(r['gbsa']=='' and (r['R_external_holdout']=='True')==(r['candidate_id'] in {cid(k) for k in R}) for r in labels))
    mm=rows(OUT/'mechanism_neighborhoods.csv');check('mechanism_handoff_mapping',[(int(r['anchor_index']),r['role'],r['code']) for r in mm]==mechanism and all(r['member_id']==(d0[r['code']]['candidate_id'] if r['code'] in old else cid(r['code'])) and r['exclusive_layer']==('D0' if r['code'] in old else owner[r['code']]) and r['sequence']==full(r['code'],reference) for r in mm))
    families=rows(OUT/'coverage_families.csv');family_groups=defaultdict(list)
    for r in families:family_groups[r['family_id']].append(r)
    check('family_three_old_background_pairs',len(family_groups)==58 and all(len(rr)==3 and {r['B'] for r in rr}==set(backgrounds[rr[0]['source_A']]) and all(h(r['source_A'],r['new_A'])==1 and r['source_A']+r['B'] in old and r['new_A'] not in seen and r['code']==r['new_A']+r['B'] and r['code'] in owner and owner[r['code']]!='R' and r['parent_id']==d0[r['source_A']+r['B']]['candidate_id'] and float(r['parent_gbsa'])==float(d0[r['source_A']+r['B']]['gbsa']) for r in rr) for rr in family_groups.values()))
    artifact_mismatches=[]
    with zipfile.ZipFile(OUT/'候选1000条_审阅交付包.zip') as z:
        for name in z.namelist():
            local=OUT/name
            if local.is_file() and z.read(name)!=local.read_bytes():artifact_mismatches.append(name)
    check('review_zip_matches_loose_deliverables',not artifact_mismatches,artifact_mismatches)
    run=ROOT/'runs'/TAG;check('PARKED_no_DONE',read(run/'PARKED')['acceptance_ok'] and read(run/'PARKED')['return_code']==3 and read(run/'checkpoints/state.json')['status']=='awaiting_labels' and not (run/'DONE').exists())
    protocol_gap=not (run/'checkpoints/fingerprint.json').exists()
    tree=ast.parse((ROOT/'scripts/reproduction'/TAG/'entrypoint.py').read_text(encoding='utf-8'));options=[arg.value for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument' for arg in node.args if isinstance(arg,ast.Constant) and isinstance(arg.value,str)]
    summary={'status':'PASS_WITH_HANDOFF_LIMITATIONS' if all(c['pass'] for c in checks) else 'FINDINGS_REQUIRE_REVIEW','model_calls_added':0,
        'read_only_original_artifacts':True,'checks_total':len(checks),'checks_failed':[c for c in checks if not c['pass']],
        'R':{'n':100,'A_unseen':sum(k[:5] not in seen for k in R),'P_overlap':len(set(R)&expected_p),'mechanism_overlap':len(set(R)&{k for _,_,k in mechanism})},
        'anchors':anchor_summary,'minimum_anchor_distance':min(h(a['code'],b['code']) for a,b in itertools.combinations(anchors,2)),
        'quotas':dict(Counter(owner.values())),'mechanism_ownership':dict(Counter(owner[k] if k not in old else 'D0' for _,_,k in mechanism)),
        'coverage':{'families':len(family_groups),'rows':len(families),'C_seen_A':sum(k[:5] in seen for k in expected_C),'C_unseen_A':sum(k[:5] not in seen for k in expected_C)},
        'pool':{'unique':len(expected_p),'source_occurrences':sum(expected.values()),'excluded_occurrences':dict(excluded)},
        'calls':ledger,'block_counts':block_counts,'max_view_mean_error':max_mean_error,
        'costs':{'whole_tree_wall_seconds':process['complete_tree_wall_seconds'],'known_CPU_subtotal_seconds':process['known_CPU_subtotal_seconds'],'whole_tree_CPU_seconds':process['complete_tree_CPU_seconds'],'prediction_wall_seconds':prediction_wall,'prediction_CPU_seconds':prediction_cpu,'CUDA_ms':cuda_ms},
        'protocol_binding_gap':{'missing_fingerprint':protocol_gap,'entrypoint_has_resume':'--resume' in options,'entrypoint_has_ingest':'--ingest' in options,'protocol':'PENDING_PROTOCOL'},
        'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu}
    (DEST/'audit_result.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (DEST/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
