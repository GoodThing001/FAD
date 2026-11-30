"""Independent saved prediction, exact split and training-only decision audit."""
import io,json,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from .formal_fixed import ROOT,OUT,DEV,CFG,write


def independent_metrics(y,p,ix):
    a=np.lexsort((ix,np.round(y,12)));b=np.lexsort((ix,np.round(p,12)));k=int(np.ceil(len(y)/10))
    return {'spearman':0. if np.ptp(p)==0 or np.ptp(y)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
            'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(y[b[:10]].min()-y.min()),
            'mae':float(abs(y-p).mean()),'rmse':float(np.sqrt(np.mean((y-p)**2)))}


def audit(partial=False):
    p=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'));frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv');y=frame.gbsa.to_numpy(float)
    groups=json.loads((OUT/'groups.json').read_text(encoding='utf-8'));recipe=pd.read_csv(OUT/'recipes.csv').fillna('');feature=np.load(ROOT/p['feature_cache'])
    lookup={k:i for i,k in enumerate(feature['feature_ids'].tolist())};plookup={k:i for i,k in enumerate(groups['P_columns'])};fragment=frame.Sequence.str[114:119].to_numpy()
    expected_units=set(recipe.recipe_id)|{'TF','A0'}|{f'INNER_{i}_{g}' for i in range(2) for g in ['P',*sorted(groups['minimum_groups'])]}
    rows=[];selection=[];missing=[];native_rows=[]
    for phase,seeds in [('random',p['random_seeds']),('group',p['group_seeds'])]:
        for seed in seeds:
            folder=DEV/'seeds'/str(seed);file=folder/'predictions.sqlite'
            if not file.exists():missing.append({'seed':seed,'missing':'all units'});continue
            split=json.loads((folder/'split.json').read_text());tr=np.array(split['train']);te=np.array(split['test'])
            if phase=='random':a,b=train_test_split(np.arange(2004),test_size=.2,random_state=seed)
            else:
                a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(np.arange(2004),groups=fragment))
                assert not set(fragment[tr])&set(fragment[te])
            assert np.array_equal(a,tr) and np.array_equal(b,te)
            assert split['candidate_id']==frame.candidate_id.iloc[te].tolist() and np.array_equal(split['truth'],y[te])
            distance=np.min(np.sum(feature['codes'][te,None,:]!=feature['codes'][tr][None,:,:],axis=2),axis=1)
            assert np.array_equal(distance,split['min_train_hamming'])
            db=sqlite3.connect(file);data=db.execute('SELECT unit,stage,recipe,state,train,test,prediction,metrics,cost,inherited_from,identifiable FROM units').fetchall()
            unitrows={row[0]:row for row in data};done={row[0] for row in data if row[3] in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE','INHERITED_IDENTICAL_RECIPE']}
            for unit in expected_units-done:missing.append({'seed':seed,'missing':unit})
            if not partial:assert done==expected_units
            for unit,stage,rid,status,train,test,blob,stored,cost,inherited,identifiable in data:
                if status not in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE','INHERITED_IDENTICAL_RECIPE']:continue
                train=np.array(json.loads(train));test=np.array(json.loads(test));assert not set(train)&set(test)
                z=np.load(io.BytesIO(blob));prediction=z['prediction'];views=z['raw_views']
                assert prediction.shape==(len(test),) and views.shape==(8,len(test)) and np.isfinite(prediction).all()
                assert np.allclose(views.mean(0),prediction,atol=1e-5,rtol=1e-5)
                m=independent_metrics(y[test],prediction,test);original=json.loads(stored)
                assert all(np.isclose(m[k],original[k],atol=1e-10,rtol=1e-10) for k in m)
                if stage!='inner':assert np.array_equal(train,tr) and np.array_equal(test,te)
                if stage=='inner':assert set(train)|set(test)==set(tr)
                if phase=='group':assert not set(fragment[train])&set(fragment[test])
                if status=='INHERITED_IDENTICAL_PIPELINE':
                    if unit=='TF':ids=json.loads((folder/'feature_selection.json').read_text())['selected_columns']
                    elif stage=='inner':ids=groups['P_columns']+sorted(groups['minimum_groups'][rid])
                    else:ids=recipe.set_index('recipe_id').loc[unit,'feature_ids'].split('|')
                    xp=feature['P'][:,[plookup[k] for k in ids if k in plookup]];e=[lookup[k] for k in ids if k in lookup]
                    x=np.column_stack([xp,feature['extra'][:,e]]) if e else xp
                    keep=np.ptp(x[train],axis=0)!=0;basekeep=np.ptp(feature['P'][train],axis=0)!=0
                    assert np.array_equal(x[train][:,keep],feature['P'][train][:,basekeep]) and np.array_equal(x[test][:,keep],feature['P'][test][:,basekeep])
                rows.append({'phase':phase,'seed':seed,'unit':unit,'stage':stage,'recipe_id':rid,'status':status,'identifiable':bool(identifiable),**m,**{'cost_'+k:v for k,v in json.loads(cost).items() if isinstance(v,(float,int)) or v is None}})
            choice=folder/'feature_selection.json'
            if choice.exists():
                chosen=json.loads(choice.read_text());inner=[]
                for i in range(2):
                    base=json.loads(unitrows[f'INNER_{i}_P'][7])['spearman'];d={}
                    for g in groups['minimum_groups']:d[g]=json.loads(unitrows[f'INNER_{i}_{g}'][7])['spearman']-base
                    inner.append(d)
                eligible=[g for g in groups['minimum_groups'] if inner[0][g]>0 and inner[1][g]>0 and (inner[0][g]+inner[1][g])/2>=.005]
                eligible.sort(key=lambda g:(-(inner[0][g]+inner[1][g])/2,p['raw_group_column_counts'][g],g))
                assert chosen['selected_groups']==eligible[:3] and not chosen['outer_test_used_for_selection']
                selection.append({'phase':phase,'seed':seed,'selected_groups':'|'.join(chosen['selected_groups']),'selected_column_count':len(chosen['selected_columns']),'group_inner_deltas':json.dumps(chosen['group_inner_deltas'])})
            native=folder/'A0_native/fit1/trace.json'
            if native.exists() and 'A0' in done:
                trace=json.loads(native.read_text());summary=json.loads((native.parent/'summary.json').read_text());index=json.loads((folder/'A0_native/indices.json').read_text())
                f=np.array(index['F']);v=np.array(index['V']);assert set(f)|set(v)==set(tr) and not set(f)&set(v)
                if phase=='group':assert not set(fragment[f])&set(fragment[v])
                assert 1<=len(trace['updates'])<=30 and len(trace['validations'])==len(trace['updates'])+1
                selected=0;best=trace['validations'][0]['primary']
                for row in trace['validations'][1:]:
                    if row['primary']>best+.0001:best=row['primary'];selected=row['actual_updates']
                assert selected==summary['selected_epoch']
                stats=np.load(folder/'A0_native/full_D_statistics.npz');target=y[tr].astype(np.float32).astype(np.float64)
                assert np.allclose(stats['actual_mean'],[target.mean()],atol=1e-12,rtol=1e-12)
                assert np.allclose(stats['actual_scale'],[target.std()],atol=1e-12,rtol=1e-12)
                inventory=json.loads((native.parent/'optimizer_inventory.json').read_text())
                assert inventory['trainable_parameter_count']==28544983 and inventory['optimizer_equals_native_learnable_inventory']
                for step,row in enumerate(trace['batches'],start=1):
                    batch=np.load(native.parent/f'batch_{step}.npz');ctx=batch['context_indices'];query=batch['query_indices']
                    assert set(ctx)|set(query)==set(f) and not set(ctx)&set(query)
                    assert np.allclose(batch['y_train'],(y[ctx]-y[ctx].mean())/max(y[ctx].std(),1e-8),atol=1e-5,rtol=1e-5)
                    loss=np.load(native.parent/f'pinball_{step}.npz');error=loss['target'][...,None]-loss['quantiles'];alpha=loss['alpha']
                    assert np.isclose(np.maximum(alpha*error,(alpha-1)*error).mean(),loss['loss'],atol=1e-5,rtol=1e-5)
                native_rows.append({'phase':phase,'seed':seed,'updates':len(trace['updates']),'selected_epoch':selected,'selected_initial':selected==0})
            db.close()
    result={'status':'PASS' if not missing else 'PARTIAL','expected_main_units':188*60,'completed_main_units':len(rows),
            'missing':missing,'seeds_with_feature_selection':len(selection),'native_completed':len(native_rows),
            'additional_model_calls':0,'original_full_column_scope_complete':False}
    pd.DataFrame(rows).to_csv(OUT/'all_metrics_per_seed.csv',index=False);pd.DataFrame(selection).to_csv(OUT/'feature_selection_per_split.csv',index=False);pd.DataFrame(native_rows).to_csv(OUT/'native_selection_per_seed.csv',index=False)
    write(OUT/'independent_array_audit.json',result);return result
