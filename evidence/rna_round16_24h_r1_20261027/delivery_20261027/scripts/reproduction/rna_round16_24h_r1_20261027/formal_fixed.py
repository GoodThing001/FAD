"""Two disjoint GPU shards of the complete fixed-TabICL increment matrix."""
import argparse,gc,io,json,os,pickle,random,sqlite3,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,rankdata
from sklearn.model_selection import train_test_split,GroupShuffleSplit
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
TAG='rna_round16_24h_r1_20261027';OUT=ROOT/'reports'/TAG;DEV=OUT/'development'
CFG=ROOT/'configs/experiments'/TAG


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def metrics(y,p,indices):
    truth=np.lexsort((indices,np.round(y,12)));pred=np.lexsort((indices,np.round(p,12)));k=int(np.ceil(len(y)/10))
    return {'spearman':0. if np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
            'top10_recall':len(set(truth[:k])&set(pred[:k]))/k,'best10_regret':float(min(y[pred[:10]])-min(y)),
            'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}


def derived(seed,part):
    return int(np.random.SeedSequence([int(seed),int(part)]).generate_state(1,dtype=np.uint32)[0])


def split(indices,groups,seed,phase,fraction=.2):
    if phase=='random':return tuple(np.asarray(v) for v in train_test_split(indices,test_size=fraction,random_state=seed))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(indices,groups=groups[indices]))
    train,test=indices[a],indices[b];assert not set(groups[train])&set(groups[test]);return train,test


class Runtime:
    def __init__(self,plan):
        setup_started=time.perf_counter()
        self.plan=plan;sys.path.insert(0,str(ROOT/plan['source_path']/'src'))
        import torch
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        assert __version__=='2.2.0';self.torch=torch;self.cls=TabICLRegressor
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(28*2**30/torch.cuda.get_device_properties(0).total_memory)
        estimator=self.cls(**self.kwargs(0));estimator._resolve_device();load_started=time.perf_counter();estimator._load_model();load_seconds=time.perf_counter()-load_started
        self.model=estimator.model_.eval();self.model_config=estimator.model_config_;self.model_path=estimator.model_path_
        self.Recorder=__import__('scripts.reproduction.tabicl_round10_20261025.model',fromlist=['Recorder']).Recorder
        self.startup={'runtime_setup_seconds':time.perf_counter()-setup_started,'weight_load_seconds':load_seconds,
                      'process_start_to_ready_seconds':time.time()-float(os.environ.get('R16_WORKER_START_UNIX',time.time()))}

    def kwargs(self,seed):
        return dict(self.plan['inference_kwargs'],n_estimators=8,norm_methods=['none','power'],feat_shuffle_method='latin',outlier_threshold=4.,
            allow_auto_download=False,checkpoint_version='tabicl-regressor-v2-20260212.ckpt',device='cuda:0',
            random_state=int(seed),verbose=False,model_path=str(ROOT/self.plan['weight_path']))

    def run(self,x,y,train,test,seed,save=None,context_done=None,predict_start=None):
        self.torch.cuda.synchronize();started=time.perf_counter();cpu=time.process_time()
        estimator=self.cls(**self.kwargs(seed));estimator.model_=self.model
        estimator.model_config_=self.model_config;estimator.model_path_=self.model_path
        estimator._load_model=lambda:None
        estimator.fit(x[train],y[train]);self.torch.cuda.synchronize();fit=time.perf_counter()-started
        if context_done is not None:context_done()
        before={k:estimator.y_scaler_.__dict__[k].copy() for k in ['mean_','scale_']}
        rec=self.Recorder(estimator);begin=self.torch.cuda.Event(enable_timing=True);end=self.torch.cuda.Event(enable_timing=True)
        if predict_start is not None:predict_start()
        begin.record();t=time.perf_counter()
        try:
            with self.torch.inference_mode():prediction,parts=rec.predict(x[test],capture=True)
            end.record();self.torch.cuda.synchronize()
        finally:rec.close()
        prediction_seconds=time.perf_counter()-t
        assert all(np.array_equal(before[k],estimator.y_scaler_.__dict__[k]) for k in before)
        target=np.asarray(y[train],np.float32).astype(np.float64)
        assert np.allclose(before['mean_'],[target.mean()],atol=1e-12,rtol=1e-12)
        if save is not None:
            save.parent.mkdir(parents=True,exist_ok=True);estimator.__dict__.pop('_load_model')
            np.savez_compressed(save.with_suffix('.prediction.npz'),prediction=prediction,raw_views=parts['raw'])
            estimator.__dict__.pop('_batch_forward',None)
            estimator.save(save,save_model_weights=False,save_training_data=True,save_kv_cache=False)
        cost={'context_seconds':fit,'prediction_seconds':prediction_seconds,'cold_model_load_seconds':None,
              'cpu_seconds':time.process_time()-cpu,'CUDA_ms':begin.elapsed_time(end),'views':8,
              'actual_active_columns':int(estimator.ensemble_generator_.X_.shape[1])}
        del estimator;return prediction,parts['raw'],cost


def payload(prediction,views):
    buffer=io.BytesIO();np.savez_compressed(buffer,prediction=prediction,raw_views=views);return buffer.getvalue()


class SeedRun:
    def __init__(self,seed,phase,frame,features,recipes,groupdef,runtime,plan,shard):
        self.seed=seed;self.phase=phase;self.df=frame;self.y=frame.gbsa.to_numpy(float);self.feature=features
        self.groups=frame.Sequence.str[114:119].to_numpy();self.runtime=runtime;self.plan=plan;self.shard=shard
        self.columns=features['feature_ids'].tolist();self.extra={k:i for i,k in enumerate(self.columns)}
        self.pnames=groupdef['P_columns'];self.pindex={k:i for i,k in enumerate(self.pnames)}
        self.recipes=recipes;self.groupdef=groupdef;self.folder=DEV/'seeds'/str(seed);self.folder.mkdir(parents=True)
        self.db=sqlite3.connect(self.folder/'predictions.sqlite');self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE units(unit TEXT PRIMARY KEY, stage TEXT, recipe TEXT, state TEXT, train TEXT, test TEXT, prediction BLOB, metrics TEXT, cost TEXT, inherited_from TEXT, identifiable INTEGER)')
        inherited_path=OUT/'inherited_units'/(str(seed)+'.sqlite')
        if inherited_path.exists():
            previous=sqlite3.connect(inherited_path)
            accepted=previous.execute("SELECT * FROM units WHERE state IN ('COMPLETE','INHERITED_IDENTICAL_PIPELINE','INHERITED_IDENTICAL_RECIPE')").fetchall()
            self.db.executemany('INSERT INTO units VALUES(?,?,?,?,?,?,?,?,?,?,?)',accepted);self.db.commit();previous.close()
        self.count={'contexts_attempted':0,'contexts_completed':0,'predicts_attempted':0,'predicts_completed':0,'views_charged':0,'views_completed':0,'inherited_units':0,'completed_units':0}
        self.tr,self.te=split(np.arange(len(frame)),self.groups,seed,phase)
        distance=np.min(np.sum(features['codes'][self.te,None,:]!=features['codes'][self.tr][None,:,:],axis=2),axis=1)
        write(self.folder/'split.json',{'seed':seed,'phase':phase,'train':self.tr.tolist(),'test':self.te.tolist(),
              'candidate_id':frame.candidate_id.iloc[self.te].tolist(),'truth':self.y[self.te].tolist(),'min_train_hamming':distance.tolist()})

    def raw(self,ids):
        p=[self.pindex[k] for k in ids if k in self.pindex];e=[self.extra[k] for k in ids if k in self.extra]
        return np.column_stack([self.feature['P'][:,p],self.feature['extra'][:,e]]) if e else self.feature['P'][:,p]

    def checkpoint(self,unit):
        self.db.commit();write(self.folder/'call_ledger.json',{'seed':self.seed,**self.count})
        write(DEV/f'progress_gpu{self.shard}.json',{'seed':self.seed,'phase':self.phase,'unit':unit,'last_unix':time.time(),**self.count})
        if time.time()>self.plan['model_phase_deadline_unix']:raise TimeoutError('24h_model_phase_boundary')

    def cell(self,unit,stage,recipe,ids,train,test,baseline=None,save=False):
        previous=self.db.execute('SELECT state,train,test,prediction,metrics,cost FROM units WHERE unit=?',(unit,)).fetchone()
        if previous is not None:
            state,prior_train,prior_test,blob,result,cost=previous
            assert state in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE','INHERITED_IDENTICAL_RECIPE']
            assert np.array_equal(np.array(json.loads(prior_train)),train) and np.array_equal(np.array(json.loads(prior_test)),test)
            restored=np.load(io.BytesIO(blob));self.count['completed_units']+=1;self.count['inherited_units']+=1;self.checkpoint(unit)
            return restored['prediction'],restored['raw_views'],json.loads(result),json.loads(cost)
        x=self.raw(ids);constant=np.ptp(x[train],axis=0)==0
        inherited=False;identifiable=True
        if baseline is not None:
            base_ids,base_pred,base_views=baseline;basex=self.raw(base_ids);baseconstant=np.ptp(basex[train],axis=0)==0
            inherited=(np.array_equal(x[train][:,~constant],basex[train][:,~baseconstant]) and
                       np.array_equal(x[test][:,~constant],basex[test][:,~baseconstant]))
            identifiable=not inherited
        self.db.execute('INSERT INTO units VALUES(?,?,?,?,?,?,?,?,?,?,?)',(unit,stage,recipe,'ATTEMPTED',json.dumps(train.tolist()),json.dumps(test.tolist()),None,None,None,'',int(identifiable)))
        self.db.commit()
        if inherited:
            pred=base_pred;views=base_views;cost={'context_seconds':None,'prediction_seconds':None,'views':0,
                'proof':'exact encoded numeric inputs after training-only constant filter; same y, seed, preprocessing and views',
                'raw_columns':len(ids),'removed_training_constant_columns':np.flatnonzero(constant).tolist()}
            if save:cost['state_reference']='T0'
            status='INHERITED_IDENTICAL_PIPELINE';self.count['inherited_units']+=1
        else:
            self.count['contexts_attempted']+=1
            self.checkpoint(unit)
            state_path=self.folder/'states'/(unit+'.pkl') if save else None
            def context_done():
                self.count['contexts_completed']+=1;self.checkpoint(unit)
            def predict_start():
                self.count['predicts_attempted']+=1;self.count['views_charged']+=8;self.checkpoint(unit)
            pred,views,cost=self.runtime.run(x,self.y,train,test,self.seed,save=state_path,context_done=context_done,predict_start=predict_start)
            self.count['predicts_completed']+=1;self.count['views_completed']+=8;status='COMPLETE'
        result=metrics(self.y[test],pred,test)
        self.db.execute('UPDATE units SET state=?,prediction=?,metrics=?,cost=?,inherited_from=? WHERE unit=?',
            (status,payload(pred,views),json.dumps(result),json.dumps(cost),'T0' if inherited else '',unit))
        self.count['completed_units']+=1;self.checkpoint(unit)
        return pred,views,result,cost

    def run(self):
        P=self.pnames;auditseeds=self.plan['audit_seeds'];timing=self.plan['timing_seeds'];audit=self.seed in auditseeds
        pred,view,_,_=self.cell('T0','outer','T0',P,self.tr,self.te,save=audit or self.seed in timing)
        base=(P,pred,view)
        audit_index=auditseeds.index(self.seed) if audit else None
        auditcol=self.plan['audit_column_ids'][audit_index] if audit else None
        auditgroup=self.plan['audit_group_ids'][audit_index] if audit else None
        for r in self.recipes:
            if r['recipe_id']=='T0':continue
            if r.get('identical_recipe'):
                previous=self.db.execute('SELECT prediction,metrics,cost FROM units WHERE unit=?',(r['identical_recipe'],)).fetchone()
                assert previous is not None
                self.db.execute('INSERT INTO units VALUES(?,?,?,?,?,?,?,?,?,?,?)',(r['recipe_id'],'outer',r['recipe_id'],'INHERITED_IDENTICAL_RECIPE',json.dumps(self.tr.tolist()),json.dumps(self.te.tolist()),*previous,r['identical_recipe'],0))
                self.count['completed_units']+=1;self.count['inherited_units']+=1;self.checkpoint(r['recipe_id']);continue
            ids=r['feature_ids'].split('|')
            save=audit and (r['recipe_id']=='ADD_COL_'+str(auditcol) or r['recipe_id']=='ADD_GROUP_'+str(auditgroup))
            self.cell(r['recipe_id'],'outer',r['recipe_id'],ids,self.tr,self.te,baseline=base,save=save)
        innerpairs=[];changes={g:[] for g in self.groupdef['minimum_groups']}
        for fold in range(2):
            tr,te=split(self.tr,self.groups,derived(self.seed,100+fold),self.phase)
            innerpairs.append({'train':tr.tolist(),'test':te.tolist()})
            p,v,score,_=self.cell('INNER_'+str(fold)+'_P','inner','P',P,tr,te)
            innerbase=(P,p,v)
            for g,cols in sorted(self.groupdef['minimum_groups'].items()):
                _,_,result,_=self.cell('INNER_'+str(fold)+'_'+g,'inner',g,P+sorted(cols),tr,te,baseline=innerbase)
                changes[g].append(result['spearman']-score['spearman'])
        eligible=[g for g,d in changes.items() if all(x>0 for x in d) and np.mean(d)>=.005]
        rawcounts=self.plan.get('raw_group_column_counts',{})
        eligible.sort(key=lambda g:(-float(np.mean(changes[g])),rawcounts.get(g,len(self.groupdef['minimum_groups'][g])),g))
        chosen=eligible[:3];ids=P+sorted(set().union(*(set(self.groupdef['minimum_groups'][g]) for g in chosen))) if chosen else P
        write(self.folder/'feature_selection.json',{'seed':self.seed,'phase':self.phase,'inner_splits':innerpairs,
            'group_inner_deltas':changes,'eligible':eligible,'selected_groups':chosen,'selected_columns':ids,
            'rule':'both inner gains >0, mean>=.005; at most3, mean desc/column count asc/ID asc',
            'outer_test_used_for_selection':False})
        self.cell('TF','factorial','TF',ids,self.tr,self.te,baseline=base,save=audit or self.seed in timing)
        from .native_adapter import adapt
        unit='A0';self.db.execute('INSERT INTO units VALUES(?,?,?,?,?,?,?,?,?,?,?)',
            (unit,'factorial',unit,'ATTEMPTED',json.dumps(self.tr.tolist()),json.dumps(self.te.tolist()),None,None,None,'',1));self.db.commit()
        pred,views,cost=adapt(self.runtime,self.df,self.feature['P'],self.tr,self.te,self.seed,self.phase,self.folder/'A0_native',self.plan)
        self.db.execute('UPDATE units SET state=?,prediction=?,metrics=?,cost=? WHERE unit=?',
            ('COMPLETE',payload(pred,views),json.dumps(metrics(self.y[self.te],pred,self.te)),json.dumps(cost),unit))
        self.count['completed_units']+=1;self.checkpoint(unit)
        write(self.folder/'COMPLETE_FIXED.json',{'status':'COMPLETE_FIXED_TABICL_MATRIX','seed':self.seed,
            'expected_outer_recipe_rows':len(self.recipes),'expected_inner_units':2*(len(self.groupdef['minimum_groups'])+1),'TF':1,
            'native_adaptation_status':self.plan['native_adaptation_status'],'counts':self.count})
        self.db.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);a=parser.parse_args()
    DEV.mkdir(parents=True,exist_ok=True);plan=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'))
    feature=np.load(ROOT/plan['feature_cache']);frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv')
    assert frame.candidate_id.tolist()==feature['candidate_id'].tolist() and len(frame)==2004
    recipes=pd.read_csv(OUT/'recipes.csv').fillna('').to_dict('records');groups=json.loads((OUT/'groups.json').read_text(encoding='utf-8'))
    runtime=Runtime(plan)
    write(DEV/f'runtime_gpu{a.shard}.json',runtime.startup)
    seeds=[(s,'random') for s in plan['random_seeds']]+[(s,'group') for s in plan['group_seeds']]
    for j,(seed,phase) in enumerate(seeds):
        if j%2!=a.shard:continue
        try:SeedRun(seed,phase,frame,feature,recipes,groups,runtime,plan,a.shard).run()
        except BaseException as exc:
            write(DEV/f'FAILED_gpu{a.shard}.json',{'seed':seed,'phase':phase,'reason':repr(exc),'traceback':traceback.format_exc()});raise
    write(DEV/f'DONE_gpu{a.shard}.json',{'status':'COMPLETE_FIXED_SHARD','shard':a.shard,'seeds':30})


if __name__=='__main__':main()
