"""CPU audit of frozen records using direct covariance and distance calculations."""
import csv
import time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata,pearsonr
from .common import ROOT,CFG,OUT,read,write,rows,data,code_array,derived,number,POSITIONS


def inspect_geometry(path, known_codes, pool_codes, reference_codes, known_labels, prediction, seed):
    with np.load(path/'representation.npz') as z:
        saved={k:z[k] for k in z.files}
    scale=float(np.std(known_labels));assert abs(scale-float(saved['label_scale']))<1e-12
    known_pred,pool_pred,reference_pred=prediction
    for name,codes,pred in [('known',known_codes,known_pred),('pool',pool_codes,pool_pred),('reference',reference_codes,reference_pred)]:
        assert np.array_equal(saved[name+'_codes'],codes) and np.array_equal(saved[name+'_prediction'],pred)
    merged=np.concatenate([known_codes,pool_codes]);responses=np.r_[known_pred,pool_pred]
    expected=np.sort(np.random.default_rng(derived(seed,31)).choice(len(merged),min(256,len(merged)),replace=False))
    assert saved['landmark_indices'].tolist()==expected.tolist()
    land,lp=merged[expected],responses[expected]
    def K(codes,pred):
        return .5*np.exp(-12*cdist(codes,land,metric='hamming')/3)+.5*np.exp(-.5*((np.asarray(pred)[:,None]-lp)/scale)**2)
    gram=K(land,lp);values,vectors=np.linalg.eigh(gram)
    assert np.allclose(saved['inverse_root']@saved['inverse_root'].T,(vectors/np.maximum(values,1e-10))@vectors.T,atol=1e-6,rtol=1e-8)
    for name,codes,pred in [('L',known_codes,known_pred),('U',pool_codes,pool_pred),('reference',reference_codes,reference_pred)]:
        for i in range(0,len(codes),2048):
            assert np.allclose(saved[name][i:i+2048],K(codes[i:i+2048],pred[i:i+2048])@saved['inverse_root'],atol=1e-8,rtol=1e-8)
    direct=np.linalg.inv(np.eye(saved['L'].shape[1])+saved['L'].T@saved['L']/.1)
    assert np.allclose(saved['covariance'],direct,atol=1e-10,rtol=1e-9)
    return saved['L'],saved['U'],saved['reference'],direct


def inspect_choice(method, selection, L,U,R,C,prediction,seed):
    chosen=selection['indices_in_U'];assert len(chosen)==len(set(chosen))==900 and min(chosen)>=0 and max(chosen)<len(U)
    if method=='v2_R':
        assert chosen==np.random.default_rng(derived(seed,41)).choice(len(U),900,replace=False).tolist();return
    if method=='greedy':
        assert chosen==np.lexsort((np.arange(len(U)),prediction))[:900].tolist();return
    trace=selection['trace'];assert len(trace)==900
    remaining=np.ones(len(U),dtype=bool)
    if method=='IVR':
        C=C.copy();moment=R.T@R/len(R)
        objective=float(np.trace(C@moment))
        for step,index in enumerate(chosen):
            row=C@U[index];den=.1+U[index]@row;gain=float(row@moment@row/den)
            assert trace[step]['index']==index and abs(trace[step]['gain']-gain)<1e-8
            assert abs(trace[step]['objective_before']-objective)<1e-8
            if step%100==0 or step==899:
                projection=U@C
                scores=np.einsum('ij,ij->i',projection@moment,projection)/(.1+np.einsum('ij,ij->i',projection,U))
                assert gain>=scores[remaining].max()-1e-9
            C-=np.outer(row,row)/den
            objective=float(np.trace(C@moment))
            assert objective>=-1e-8 and abs(trace[step]['objective_after']-objective)<1e-8
            remaining[index]=False
    elif method=='LCMD':
        root=np.linalg.cholesky(C);x,z=U@root,L@root
        distances=cdist(x,z,'sqeuclidean');closest=distances.argmin(1);best=distances[np.arange(len(U)),closest]
        for step,index in enumerate(chosen):
            mass=np.bincount(closest[remaining],weights=best[remaining],minlength=len(L)+step)
            cluster=int(mass.argmax());options=np.flatnonzero(remaining&(closest==cluster))
            assert trace[step]['index']==index and closest[index]==cluster
            assert best[index]>=best[options].max()-1e-10 and abs(trace[step]['cluster_mass']-mass[cluster])<1e-7
            remaining[index]=False
            d=cdist(x,x[index:index+1],'sqeuclidean').ravel();better=d<best
            best[better]=d[better];closest[better]=len(L)+step
    else:raise AssertionError(method)


def native_predictions(folder):
    mapping={};blocks=0
    for file in sorted(folder.glob('*.npz')):
        with np.load(file) as z:
            assert z['raw_views'].shape==(8,len(z['prediction']))
            assert np.allclose(z['raw_views'].mean(0),z['prediction'],atol=1e-5,rtol=1e-5)
            for identity,value in zip(z['candidate_id'],z['prediction']):
                assert str(identity) not in mapping;mapping[str(identity)]=float(value)
        blocks+=1
    return mapping,blocks


def audit():
    start,cpu=time.time(),time.process_time();frame,keys,y,digest=data();ids=np.array([r['candidate_id'] for r in frame])
    records=rows(OUT/'metrics.csv');lookup={(r['stage'],r['phase'],int(r['seed']),r['method']):r for r in records}
    dev=read(OUT/'development_decision.json');winner=dev['winner']
    specs=[s for s in read(CFG/'shared_splits.json') if s['stage']=='development' or winner is not None]
    checks={'cells':0,'evaluations':0,'physical_prediction_blocks':0,'selector_steps':0,'IVR_full_argmax_checks':0}
    differences={}
    for spec in specs:
        folder=OUT/spec['stage']/spec['phase']/str(spec['seed'])
        L,U,H=[spec[k] for k in ['L','U','H']]
        assert len(L)==400 and not(set(L)&set(U) or set(L)&set(H) or set(U)&set(H)) and set(L+U+H)==set(range(2004))
        if spec['phase']=='group':assert not set(map(int,keys[L]>>14))&set(map(int,keys[H]>>14)) and not set(map(int,keys[U]>>14))&set(map(int,keys[H]>>14))
        commit=read(folder/'committed_batches.json');reveal=read(folder/'oracle_reveal.json');selection=read(folder/'selection.json')
        expected=['v2_R','IVR','LCMD','greedy'] if spec['stage']=='development' else ['v2_R',winner,'greedy']
        assert list(commit['methods'])==expected and not commit['U_labels_used'] and not commit['H_labels_used']
        assert commit['committed_unix']<=reveal['reveal_unix']
        with np.load(folder/'initial_context/inputs.npz') as z:
            assert z['candidate_id'].tolist()==ids[L].tolist() and np.array_equal(z['labels'],y[L]) and np.array_equal(z['codes'],code_array(keys[L]))
        p,blocks=native_predictions(folder/'initial_context/acquisition');checks['physical_prediction_blocks']+=blocks
        assert set(p)==set(ids[L+U]) and not set(p)&set(ids[H])
        pl,pu=[np.array([p[str(ids[i])] for i in indices]) for indices in [L,U]]
        fl,fu,fr,c=inspect_geometry(folder/'geometry',code_array(keys[L]),code_array(keys[U]),code_array(keys[U]),y[L],(pl,pu,pu),spec['seed'])
        for method in expected:
            batch=commit['methods'][method]
            assert len(batch)==len(set(batch))==900 and set(batch)<=set(U)
            assert batch==[U[i] for i in selection[method]['indices_in_U']]
            assert commit['candidate_ids'][method]==ids[batch].tolist() and reveal['selected_labels'][method]==y[batch].tolist()
            inspect_choice(method,selection[method],fl,fu,fr,c,pu,spec['seed'])
            if method in ['IVR','LCMD']:checks['selector_steps']+=900
            if method=='IVR':checks['IVR_full_argmax_checks']+=10
        for method in ['initial']+expected:
            context=folder/'initial_context' if method=='initial' else folder/method/'context'
            training=L if method=='initial' else sorted(L+commit['methods'][method],key=lambda i:frame[i]['candidate_id'])
            with np.load(context/'inputs.npz') as z:
                assert z['candidate_id'].tolist()==ids[training].tolist() and np.array_equal(z['labels'],y[training]) and np.array_equal(z['codes'],code_array(keys[training]))
            with np.load(context/'statistics.npz') as z:
                target=y[training].astype(np.float32).astype(float)
                assert np.allclose(z['mean'],target.mean(),atol=1e-12) and np.allclose(z['scale'],target.std(),atol=1e-12)
            path=folder/'initial_evaluation.npz' if method=='initial' else folder/method/'evaluation.npz'
            raw,n=native_predictions(context/'H_evaluation');checks['physical_prediction_blocks']+=n
            with np.load(path) as z:
                assert z['indices'].tolist()==H and np.array_equal(z['truth'],y[H]) and set(raw)==set(ids[H])
                assert np.array_equal(z['prediction'],np.array([raw[str(ids[i])] for i in H]))
                actual={'spearman':float(pearsonr(rankdata(z['truth']),rankdata(z['prediction'])).statistic),
                        'mae':float(np.mean(abs(z['truth']-z['prediction']))),'rmse':float(np.sqrt(np.mean((z['truth']-z['prediction'])**2)))}
            r=lookup[spec['stage'],spec['phase'],spec['seed'],method]
            assert all(abs(float(r[k])-v)<1e-12 for k,v in actual.items())
            if method!='initial':
                initial=float(lookup[spec['stage'],spec['phase'],spec['seed'],'initial']['spearman'])
                assert abs(float(r['learning_increment'])-(actual['spearman']-initial))<1e-12
            checks['evaluations']+=1
        checks['cells']+=1
    for stage in ['development']+(['confirmation'] if winner else []):
        decision=read(OUT/(stage+'_decision.json'));summary=decision['phases']
        for phase,stream in [('group',10),('random',20)]:
            seeds=sorted({s['seed'] for s in specs if s['stage']==stage and s['phase']==phase})
            for method,comparison in summary[phase]['comparisons'].items():
                for metric in ['spearman','mae','rmse']:
                    diff=np.array([float(lookup[stage,phase,s,method][metric])-float(lookup[stage,phase,s,'v2_R'][metric]) for s in seeds])
                    base=np.array([float(lookup[stage,phase,s,'v2_R'][metric]) for s in seeds])
                    for name,values in [(metric,diff)]+([] if metric=='spearman' else [(metric+'_relative',diff/base)]):
                        draws=np.random.default_rng(derived(20261103,stream)).integers(0,len(values),(10000,len(values)))
                        ci=np.quantile(values[draws].mean(1),[.025,.975]);r=comparison[name]
                        assert abs(r['mean']-values.mean())<1e-12 and np.allclose(r['CI95'],ci,atol=1e-12,rtol=0)
                        oriented=values if metric=='spearman' else -values
                        assert r['better']==int((oriented>1e-12).sum()) and r['worse']==int((oriented< -1e-12).sum())
        if stage=='development':
            eligible=[m for m in ['IVR','LCMD'] if summary['group']['comparisons'][m]['spearman']['mean']>0 and summary['random']['comparisons'][m]['spearman']['mean']>=-.005]
            expected=max(eligible,key=lambda m:summary['group']['comparisons'][m]['spearman']['mean']) if eligible else None
            assert winner==expected
        else:
            g,r=[summary[p]['comparisons'][winner]['spearman'] for p in ['group','random']]
            passed=g['mean']>=.005 and g['CI95'][0]>0 and r['CI95'][0]>=-.005 and all(summary[p]['comparisons'][winner][m+'_relative']['CI95'][1]<=.01 for p in ['group','random'] for m in ['mae','rmse'])
            assert decision['promote']==passed
    ledger=read(OUT/'call_ledger.json')
    assert ledger['model_loads_attempted']==ledger['model_loads_completed']==1
    assert ledger['contexts_attempted']==ledger['contexts_completed']==checks['evaluations']
    assert ledger['predicts_attempted']==ledger['predicts_completed']==checks['physical_prediction_blocks']
    assert ledger['views_charged']==ledger['views_completed']==8*checks['physical_prediction_blocks']
    for path,saved in read(OUT/'preserved_inputs/files.json').items():assert (ROOT/path).read_bytes()==(OUT/'preserved_inputs'/saved).read_bytes(),path
    return {'status':'PASS',**checks,'independent_metric_and_selector_imports':False,
            'IVR_audit_scope':'every update gain and objective; all candidates at every 100th step and last step',
            'LCMD_audit_scope':'all 900 choices per cell','v2_and_R100_preserved':True,
            'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start}


def audit_generation():
    start,cpu=time.time(),time.process_time();frame,keys,y,digest=data();folder=OUT/'generation'
    decision=read(OUT/'decision.json');assert decision['promote']
    domain=read(folder/'domain.json');pool,ref=domain['pool'],domain['reference']
    assert len(pool)==len(set(pool))==32768 and len(ref)==len(set(ref))==8192
    excluded=set(map(int,keys))|set(domain['R']);assert not set(pool)&excluded and not set(ref)&excluded
    rng=np.random.default_rng(domain['seed']);draw=[];used=excluded.copy()
    while len(draw)<32768:
        k=int(rng.integers(0,4**12))
        if k not in used:draw.append(k);used.add(k)
    assert sorted(draw)==pool
    mapping,blocks=native_predictions(folder/'context/acquisition')
    p=lambda values:np.array([mapping[f'Q_{int(k):08d}'] for k in values])
    L,U,R,C=inspect_geometry(folder/'geometry',code_array(keys),code_array(pool),code_array(ref),y,(p(keys),p(pool),p(ref)),domain['seed'])
    selection=read(folder/'selection.json');indices={k:i for i,k in enumerate(pool)}
    inspect_choice(selection['method'],{'indices_in_U':[indices[k] for k in selection['selected']],'trace':selection['trace']},L,U,R,C,p(pool),domain['seed'])
    candidates=rows(OUT/'main/candidates_1000.csv');old=rows(ROOT/'reports/one_shot_1000_predict_gain_v2_20261031/main/candidates_1000.csv')
    oldR=[r for r in old if r['exclusive_layer']=='R'];newR=[r for r in candidates if r['exclusive_layer']=='R']
    assert [(r['candidate_id'],r['Sequence']) for r in oldR]==[(r['candidate_id'],r['Sequence']) for r in newR]
    assert len(candidates)==len({r['candidate_id'] for r in candidates})==len({r['Sequence'] for r in candidates})==1000
    original=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
    for row in candidates:
        assert len(row['Sequence'])==149 and not row['gbsa'] and row['protocol_id']=='PENDING_PROTOCOL'
        assert all(row['Sequence'][j]==original[j] for j in range(149) if j+1 not in POSITIONS)
        assert number(row['code']) not in set(map(int,keys)) and float(row['pred_gbsa'])==mapping[f'Q_{number(row["code"]):08d}']
    template=rows(OUT/'main/labels_return_template.csv');assert len(template)==1000 and all('failure_reason' in r and not r['gbsa'] for r in template)
    ledger=read(OUT/'call_ledger.json');before=read(OUT/'replay_independent_audit.json')
    assert ledger['contexts_attempted']==ledger['contexts_completed']==before['evaluations']+1
    assert ledger['predicts_attempted']==ledger['predicts_completed']==before['physical_prediction_blocks']+blocks
    return {'status':'PASS','candidates':1000,'R_preserved':100,'new_training_candidates':900,'model_predictions_added_by_audit':0,
            'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start}
