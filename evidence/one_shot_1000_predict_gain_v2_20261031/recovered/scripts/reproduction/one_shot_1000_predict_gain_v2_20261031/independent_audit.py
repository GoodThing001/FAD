"""Saved-array CPU audit with an independent lazy-greedy implementation."""
import csv
import heapq
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import pearsonr,rankdata

ROOT=Path(__file__).resolve().parents[3]
TAG='one_shot_1000_predict_gain_v2_20261031'
OUT=ROOT/'reports'/TAG;CFG=ROOT/'configs/experiments'/TAG

def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def integers(seed,stream):return int(np.random.SeedSequence([2026103101,int(seed),int(stream)]).generate_state(1,dtype=np.uint32)[0])
def dist(left,right):
    output=np.zeros((len(left),len(right)),dtype=np.uint8)
    for position in range(12):output+=left[:,position,None]!=right[None,:,position]
    return output
def closest(query,known):
    best=np.full(len(query),12,dtype=np.uint8)
    for start in range(0,len(known),512):best=np.minimum(best,dist(query,known[start:start+512]).min(axis=1))
    return best

def saved_query_values(folder):
    reuse=folder/'reuse.json'
    if reuse.exists():return saved_query_values(folder.parent/load(reuse)['source_query_directory'])
    values={}
    for path in sorted(folder.glob('[0-9][0-9][0-9][0-9].npz')):
        saved=np.load(path)
        for key,value in zip(saved['candidate_id'],saved['prediction']):
            assert str(key) not in values
            values[str(key)]=float(value)
    return values

def lazy_greedy(matrix,base,weights,budget,initial=()):
    """Certify every selection using submodular upper bounds, independently of incremental updates."""
    best=base.astype(np.int16)**2;chosen=list(initial);banned=set(chosen)
    if chosen:best=np.minimum(best,np.asarray(matrix[chosen],dtype=np.int16).min(axis=0)**2)
    heap=[]
    for start in range(0,len(matrix),1024):
        square=np.asarray(matrix[start:start+1024],dtype=np.int16)**2
        scores=(np.maximum(best-square,0).astype(np.int64)*weights).sum(axis=1)
        heap.extend((-int(score),start+i,0) for i,score in enumerate(scores) if start+i not in banned)
    heapq.heapify(heap)
    for step in range(budget):
        while True:
            upper,index,stamp=heapq.heappop(heap)
            if stamp==step:break
            score=int(np.maximum(best-np.asarray(matrix[index],dtype=np.int16)**2,0).astype(np.int64)@weights)
            heapq.heappush(heap,(-score,index,step))
        chosen.append(index);best=np.minimum(best,np.asarray(matrix[index],dtype=np.int16)**2)
    return chosen

def all_prediction_blocks(stage):
    count=0;rows=0;max_error=0.
    for path in (OUT/stage).rglob('*.npz'):
        if not path.stem.isdigit():continue
        z=np.load(path);assert z['raw_views'].shape==(8,len(z['prediction']))
        error=float(np.max(abs(z['raw_views'].mean(axis=0)-z['prediction'])));max_error=max(max_error,error)
        assert np.allclose(z['raw_views'].mean(axis=0),z['prediction'],atol=1e-5,rtol=1e-5)
        keys=z['codes'];assert np.array_equal(np.lexsort(keys[:,::-1].T),np.arange(len(keys)))
        assert len(keys)<=256 and np.isfinite(z['prediction']).all()
        cost=load(path.with_name(path.stem+'_cost.json'));assert cost['views']==8
        assert sum(v['batch'] for v in cost['observations'])==8
        assert all(v['dtype']=='torch.float32' and not v['grad'] and not v['amp'] for v in cost['observations'])
        rows+=len(keys);count+=1
    return {'physical_predict_blocks':count,'queried_rows':rows,'maximum_native_view_mean_error':max_error}

def audit_replay(stage):
    wall=time.perf_counter();cpu=time.process_time();z=np.load(OUT/'D0_inputs.npz');codes=z['encoded'];ids=z['candidate_id'];y=z['y'];keys=z['codes']
    schedule=load(CFG/'shared_splits.json');records=[];cells=0;geometry_runs=0;context_count=0
    for item in schedule.values():
        if item['stage']!=stage:continue
        seed=item['seed'];h=np.array(item['H'],dtype=int)
        for size in [200,400,800]:
            path=OUT/stage/str(seed)/f'L{size}';assert (path/'COMPLETE.json').exists()
            spec=item['levels'][str(size)];l=np.array(spec['L'],dtype=int);u=np.array(spec['U'],dtype=int);budget=spec['budget']
            assert not set(l)&set(u) and not (set(l)|set(u))&set(h) and len(set(l)|set(u)|set(h))==2004
            if item['phase']=='group':assert not {k[:5] for k in keys[l]}&{k[:5] for k in keys[h]} and not {k[:5] for k in keys[u]}&{k[:5] for k in keys[h]}
            batches=load(path/'selection/selected_batches.json');expected_methods=['R','G','D','V','E'] if stage=='development' else load(OUT/'development_decision.json')['confirmation_methods']
            assert set(batches)==set(expected_methods) and len(expected_methods)==len(set(expected_methods))
            np.testing.assert_array_equal(np.load(path/'selection/initial_context/inputs.npz')['candidate_id'],ids[l])
            initial=np.load(path/'initial_evaluation.npz');assert np.array_equal(initial['truth'],y[h])
            native_initial=saved_query_values(path/'selection/initial_context/H_evaluation')
            np.testing.assert_array_equal(initial['prediction'],[native_initial[str(key)] for key in ids[h]])
            initial_rho=float(pearsonr(rankdata(y[h]),rankdata(initial['prediction'])).statistic)
            for method,batch in batches.items():
                choice=np.array(batch['local_indices'],dtype=int);assert len(choice)==len(set(choice))==budget
                selected=u[choice];assert batch['labels_revealed_during_selection']==0
                assert batch['candidate_ids']==ids[selected].tolist()
                submission=load(path/(method+'_submission.json'));assert submission['selected_indices']==selected.tolist() and submission['submitted_before_reveal']
                evaluation=np.load(path/method/'evaluation.npz');context=np.load(path/method/'final_context/inputs.npz')
                train=np.array(sorted(np.r_[l,selected],key=lambda i:ids[i]),dtype=int)
                np.testing.assert_array_equal(evaluation['train_indices'],train);np.testing.assert_array_equal(context['candidate_id'],ids[train]);np.testing.assert_array_equal(context['labels'],y[train])
                assert not set(train)&set(h);np.testing.assert_array_equal(evaluation['truth'],y[h]);np.testing.assert_array_equal(evaluation['indices'],h)
                p=evaluation['prediction'];computed={'spearman':float(pearsonr(rankdata(y[h]),rankdata(p)).statistic),'mae':float(abs(y[h]-p).mean()),'rmse':float(np.sqrt(np.mean((y[h]-p)**2)))}
                native_final=saved_query_values(path/method/'final_context/H_evaluation')
                np.testing.assert_array_equal(p,[native_final[str(key)] for key in ids[h]])
                record=load(path/method/'record.json')
                for metric,value in computed.items():assert abs(value-record[metric])<1e-12
                assert abs(record['initial_spearman']-initial_rho)<1e-12
                assert abs(record['learning_increment']-(computed['spearman']-initial_rho))<1e-12
                assert load(path/method/'final_context/context.json')['seed']==item['model_seed']
                if method=='R':expected=np.random.default_rng(integers(seed,10+size)).choice(len(u),budget,replace=False).tolist();assert choice.tolist()==expected
                elif method=='G':
                    prediction=np.load(path/'selection/G_predictions.npz')['prediction'];expected=np.lexsort((np.arange(len(u)),prediction))[:budget]
                    np.testing.assert_array_equal(choice,expected)
                else:
                    weight=np.load(path/'selection'/(method+'_weights.npz'));risk=weight['risk']
                    ranks=np.rint(2*rankdata(risk)).astype(np.int64)
                    expected=np.ones(len(u),dtype=np.int64) if np.ptp(risk)==0 else (ranks.max()-ranks.min())+ranks-ranks.min()
                    np.testing.assert_array_equal(weight['numerator'],expected)
                    matrix=dist(codes[u],codes[u]);base=closest(codes[u],codes[l]);expected_choice=lazy_greedy(matrix,base,expected,budget)
                    assert choice.tolist()==expected_choice;geometry_runs+=1
                    if method=='V':
                        sensitivity=np.load(path/'selection/V_contexts/sensitivity.npz');np.testing.assert_array_equal(np.var(sensitivity['predictions'],axis=0,ddof=1),risk)
                        subsets=load(path/'selection/V_contexts/subset_mapping.json')['subsets_local_to_L']
                        for member,subset in enumerate(subsets):
                            expected_subset=np.sort(np.random.default_rng(integers(seed,1000+size*10+member)).choice(size,int(np.floor(.8*size)),replace=False))
                            np.testing.assert_array_equal(expected_subset,subset)
                            inputs=np.load(path/'selection/V_contexts'/f'member_{member}'/'inputs.npz')
                            np.testing.assert_array_equal(inputs['candidate_id'],ids[l[subset]]);np.testing.assert_array_equal(inputs['labels'],y[l[subset]])
                            native_member=saved_query_values(path/'selection/V_contexts'/f'member_{member}'/'reference')
                            np.testing.assert_array_equal(sensitivity['predictions'][member],[native_member[str(key)] for key in ids[u]])
                    elif method=='E':
                        error=np.load(path/'selection/E_contexts/error_risk.npz');folds=load(path/'selection/E_contexts/OOF_folds.json')
                        np.testing.assert_array_equal(abs(y[l]-error['OOF_prediction']),error['OOF_absolute_error'])
                        covered=[]
                        for fold,specification in enumerate(folds):
                            tr=np.array(specification['train_local_to_L']);te=np.array(specification['validation_local_to_L']);covered.extend(te.tolist());assert not set(tr)&set(te)
                            inputs=np.load(path/'selection/E_contexts'/f'fold_{fold}'/'inputs.npz');np.testing.assert_array_equal(inputs['candidate_id'],ids[l[tr]]);np.testing.assert_array_equal(inputs['labels'],y[l[tr]])
                            native_fold=saved_query_values(path/'selection/E_contexts'/f'fold_{fold}'/'OOF')
                            np.testing.assert_array_equal(error['OOF_prediction'][te],[native_fold[str(key)] for key in ids[l[te]]])
                            np.testing.assert_array_equal(error['OOF_features'][te,49],closest(codes[l[te]],codes[l[tr]]))
                            np.testing.assert_array_equal(error['OOF_features'][te,48],error['OOF_prediction'][te])
                            for offset,length in [(0,5),(5,7)]:
                                known={tuple(c[offset:offset+length]) for c in codes[l[tr]]}
                                expected_seen=[tuple(c[offset:offset+length]) in known for c in codes[l[te]]]
                                np.testing.assert_array_equal(error['OOF_features'][te,50+(offset>0)],expected_seen)
                        assert sorted(covered)==list(range(size))
                        np.testing.assert_array_equal(error['reference_features'][:,49],closest(codes[u],codes[l]))
                        reference_native=saved_query_values(path/'selection/initial_context/E_reference')
                        np.testing.assert_array_equal(error['reference_features'][:,48],[reference_native[str(key)] for key in ids[u]])
                records.append(record)
            for context_path in path.rglob('context.json'):
                metadata=load(context_path);inputs=np.load(context_path.with_name('inputs.npz'));statistics=np.load(context_path.with_name('statistics.npz'))
                assert inputs['candidate_id'].tolist()==sorted(inputs['candidate_id'].tolist())
                labels=inputs['labels'].astype(np.float32).astype(np.float64)
                assert np.allclose(statistics['mean'],[labels.mean()],atol=1e-12,rtol=1e-12)
                assert np.allclose(statistics['scale'],[labels.std() or 1.],atol=1e-12,rtol=1e-12)
                assert metadata['optimizer_calls']==0;context_count+=1
            cells+=1
            if cells%10==0:print(f'independent CPU {stage}: {cells} cells',flush=True)
    block_summary=all_prediction_blocks(stage)
    summary={'status':'PASS_INDEPENDENT_CPU_REPLAY','stage':stage,'cells':cells,'final_units':len(records),'exact_geometry_reselections':geometry_runs,
             'independent_context_records':context_count,**block_summary,'wall_seconds':time.perf_counter()-wall,'CPU_seconds':time.process_time()-cpu,'new_model_calls':0}
    assert len(records)==(900 if stage=='development' else 600*len(load(OUT/'development_decision.json')['confirmation_methods']))
    save(OUT/(stage+'_independent_audit.json'),summary)
    independent_decision(records,stage)
    return summary

def independent_decision(records,stage):
    if stage=='development':
        eligible=[];difference={}
        absolute={}
        for method in ['D','G','V','E']:
            difference[method]={}
            for phase in ['group','random']:
                selected=[r for r in records if r['phase']==phase and r['initial_size']==400]
                lookup={(r['seed'],r['method']):r['spearman'] for r in selected};seeds=sorted({r['seed'] for r in selected});assert len(seeds)==30
                difference[method][phase]=float(np.mean([lookup[s,method]-lookup[s,'R'] for s in seeds]))
                if phase=='group':absolute[method]=float(np.mean([lookup[s,method] for s in seeds]))
            if difference[method]['group']>0 and difference[method]['random']>=-.01:eligible.append(method)
        expected=sorted(eligible,key=lambda k:(-absolute[k],['D','G','V','E'].index(k)))[0] if eligible else None
        assert load(OUT/'development_decision.json')['selected_S']==expected
        save(OUT/'development_independent_decision.json',{'selected_S':expected,'differences':difference,'candidate_set':eligible})
    else:
        decision=load(OUT/'confirmation_decision.json');chosen=load(OUT/'development_decision.json')['selected_S']
        if chosen:
            checks={}
            for phase in ['group','random']:
                selected=[r for r in records if r['phase']==phase and r['initial_size']==400];lookup={(r['seed'],r['method']):r['spearman'] for r in selected};seeds=sorted({r['seed'] for r in selected})
                delta=np.array([lookup[s,chosen]-lookup[s,'R'] for s in seeds]);rng=np.random.default_rng(integers(400,21 if phase=='group' else 22))
                bootstrap=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(axis=1);lo,hi=np.quantile(bootstrap,[.025,.975]);checks[phase]={'mean':float(delta.mean()),'CI_low':float(lo),'CI_high':float(hi)}
            passed=checks['group']['mean']>0 and checks['group']['CI_low']>0 and checks['random']['CI_low']>=-.01
        else:checks={};passed=False
        assert decision['confirmation_passed']==passed and decision['adopted_method']==(chosen if passed else 'R')
        save(OUT/'confirmation_independent_decision.json',{'selected_S':chosen,'confirmation_passed':bool(passed),'adopted_method':chosen if passed else 'R','checks':checks})

def audit_candidates():
    wall=time.perf_counter();folder=OUT/'generation';selection=load(folder/'selection.json');d0=load(OUT/'D0_keys.json')
    original=load(ROOT/'reports/one_shot_1000_design_v1_20261030/R100_frozen.json')['draw_order'];assert selection['R100']==original
    main=selection['main_nonR'];control=selection['family_control_nonR'];family=selection['family174']
    assert len(main)==len(set(main))==900 and len(control)==len(set(control))==900 and len(family)==174
    assert set(family)<=set(control)
    for name,nonR in [('main',main),('family_control_NOT_FOR_MEASUREMENT',control)]:
        rows=list(csv.DictReader((OUT/name/'candidates_1000.csv').open(encoding='utf-8-sig')))
        assert len(rows)==1000 and len({r['Sequence'] for r in rows})==1000
        assert [r['code'] for r in rows[:100]]==original and [r['code'] for r in rows[100:]]==nonR
        assert not (set(nonR)&(set(d0)|set(original)))
        assert all(r['gbsa']==r['dock']=='' and r['protocol_id']=='PENDING_PROTOCOL' for r in rows)
        assert sum(r['R_external_holdout']=='True' for r in rows)==100
        fasta=(OUT/name/'candidates_1000.fasta').read_text().splitlines();assert len(fasta)==2000
        for i,r in enumerate(rows):assert fasta[2*i]=='>'+r['candidate_id'] and fasta[2*i+1]==r['Sequence']
        template=list(csv.DictReader((OUT/name/'labels_return_template.csv').open(encoding='utf-8-sig')))
        assert len(template)==1000 and 'failure_reason' in template[0]
        for a,b in zip(rows,template):assert a['candidate_id']==b['candidate_id'] and a['Sequence']==b['sequence'] and b['gbsa']==''
    method=selection['method'];keys=load(folder/'P2_keys.json');prediction=load(folder/'all_predictions.json');lookup={k:i for i,k in enumerate(keys)}
    if method in ['D','V','E']:
        weight=np.load(folder/'selection_weights.npz');reference=weight['reference_codes'];base=closest(reference,np.array([[ 'ACGU'.index(b) for b in k] for k in d0],dtype=np.uint8))
        matrix=np.memmap(folder/'P2_UQ_distances.uint8',mode='r',dtype=np.uint8,shape=(len(keys),8192))
        for start in range(0,len(keys),1024):
            candidate=np.array([['ACGU'.index(b) for b in k] for k in keys[start:start+1024]],dtype=np.uint8)
            np.testing.assert_array_equal(matrix[start:start+1024],dist(candidate,reference))
        assert [keys[i] for i in lazy_greedy(matrix,base,weight['numerator'],900)]==main
        assert [keys[i] for i in lazy_greedy(matrix,base,weight['numerator'],726,initial=[lookup[k] for k in family])]==control
    elif method=='G':
        order=sorted(keys,key=lambda k:(prediction[k],k));assert main==order[:900];assert control==family+[k for k in order if k not in set(family)][:726]
    else:
        plan=load(CFG/'frozen_plan.json');excluded=set(d0)|set(original)|set(load(CFG/'submission_registry.json')['excluded_codes'])
        for expected,count,seed,extra in [(main,900,plan['generation_seed_streams']['fallback_R900'],set()),(control[174:],726,plan['generation_seed_streams']['constraint_R726'],set(family))]:
            rng=np.random.default_rng(seed);result=[];used=excluded|extra
            while len(result)<count:
                key=''.join('ACGU'[int(v)] for v in rng.integers(0,4,12))
                if key not in used:result.append(key);used.add(key)
            assert result==expected
    summary={'status':'PASS_INDEPENDENT_CANDIDATES','main_rows':1000,'control_rows':1000,'original_R_preserved':100,'family_control_preserved':174,'method':method,
             **all_prediction_blocks('generation'),'new_model_calls':0,'wall_seconds':time.perf_counter()-wall}
    save(OUT/'candidates_independent_audit.json',summary);return summary
