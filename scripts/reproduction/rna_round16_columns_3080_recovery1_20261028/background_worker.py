"""All scalar additions and one-hot removals on exact shared outer partitions."""
import argparse,io,json,sqlite3,time,traceback
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,rankdata
from .common import ROOT,OUT,CFG,Runtime,write,pack


def metrics(y,p,indices):
    true_order=np.lexsort((indices,np.round(y,12)));order=np.lexsort((indices,np.round(p,12)));k=int(np.ceil(len(y)/10))
    return {'spearman':0. if np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
      'top10_recall':len(set(true_order[:k])&set(order[:k]))/k,'best10_regret':float(min(y[order[:10]])-min(y)),
      'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);a=parser.parse_args()
    p=json.loads((CFG/'background_active.json').read_text(encoding='utf-8'));splits=json.loads((OUT/'shared_splits.json').read_text(encoding='utf-8'))
    dev=OUT/'background';ledger=dict(p['initial_worker_ledgers'][str(a.shard)])
    current={};worker_cap=p['context_attempt_cap']//p['workers']
    def charge(key,count):
        ledger[key]+=count
        assert ledger['contexts_attempted']<=worker_cap and ledger['predicts_attempted']<=worker_cap and ledger['views_charged']<=worker_cap*8
        checkpoint()
    def checkpoint():
        write(dev/f'worker{a.shard}_progress.json',{'pid':__import__('os').getpid(),'time_unix':time.time(),**current,'ledger':ledger})
        assert time.time()<p['deadline_unix'],'background_wall_boundary'
    try:
        runtime=Runtime(p['GPU_allocator_per_process_GiB']);z=np.load(ROOT/p['feature_cache']);frame=pd.read_csv(ROOT/p['data_path'])
        assert frame.candidate_id.tolist()==z['candidate_id'].tolist();P=z['P'];extra=z['extra'];ids=z['feature_ids'].tolist();y=frame.gbsa.to_numpy(float)
        assert ids==p['source_features']
        for item in list(splits.values())[a.shard::p['workers']]:
            seed=item['seed'];tr=np.array(item['train']);te=np.array(item['test']);current.update(seed=seed,phase=item['phase'])
            folder=dev/'seeds'/str(seed)
            if (folder/'COMPLETE.json').exists():
                checkpoint();continue
            if not folder.exists():
                folder.mkdir(parents=True,exist_ok=False);write(folder/'split.json',{**item,'candidate_id':frame.candidate_id.iloc[te].tolist(),'truth':y[te].tolist(),
                  'min_train_hamming':np.min(np.sum(z['codes'][te,None,:]!=z['codes'][tr][None,:,:],axis=2),axis=1).tolist()})
                db=sqlite3.connect(folder/'predictions.sqlite');db.execute('CREATE TABLE units(unit TEXT PRIMARY KEY, kind TEXT, feature TEXT, state TEXT, prediction BLOB, metrics TEXT, cost TEXT, identifiable INTEGER)')
            else:
                db=sqlite3.connect(folder/'predictions.sqlite')
                saved=json.loads((folder/'split.json').read_text(encoding='utf-8'))
                assert saved['train']==item['train'] and saved['test']==item['test']
            base_pred=None;base_raw=None;base_filtered=P[:,np.ptp(P[tr],axis=0)!=0]
            recipes=[('T0','baseline','',None)]+[(f'ADD_{j:04d}','add',name,j) for j,name in enumerate(ids)]+[(f'DROP_P_{j:02d}','drop',str(j),j) for j in range(48)]
            for unit,kind,feature,index in recipes:
                current['unit']=unit;checkpoint()
                prior=db.execute('SELECT kind,feature,state,prediction FROM units WHERE unit=?',(unit,)).fetchone()
                if prior is not None:
                    assert prior[0]==kind and prior[1]==feature and prior[2] in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE']
                    if kind=='baseline':
                        value=np.load(io.BytesIO(prior[3]));base_pred,base_raw=value['prediction'],value['raw_views']
                    continue
                db.execute('INSERT INTO units VALUES(?,?,?,?,?,?,?,?)',(unit,kind,feature,'ATTEMPTED',None,None,None,1));db.commit()
                if kind=='baseline':x=P
                elif kind=='add':x=np.column_stack([P,extra[:,[index]]])
                else:x=np.delete(P,index,axis=1)
                active=np.ptp(x[tr],axis=0)!=0
                identical=kind!='baseline' and np.array_equal(x[:,active],base_filtered)
                if identical:
                    pred,raw=base_pred,base_raw;cost={'context_seconds':None,'predict_seconds':None,'total_seconds':None,'views':0,
                      'reason':'identical train-filtered numeric design and query matrices; same target, split, seed and fixed model'}
                    state='INHERITED_IDENTICAL_PIPELINE';ledger['inherited']+=1
                else:
                    pred,raw,cost=runtime.run(x,y,tr,te,seed,charge);state='COMPLETE'
                if kind=='baseline':base_pred,base_raw=pred,raw
                db.execute('UPDATE units SET state=?,prediction=?,metrics=?,cost=?,identifiable=? WHERE unit=?',
                    (state,pack(pred,raw),json.dumps(metrics(y[te],pred,te)),json.dumps(cost),int(not identical),unit));db.commit()
                ledger['accepted']+=1;checkpoint()
            assert db.execute('SELECT count(*) FROM units').fetchone()[0]==4995;db.close()
            from .audit import audit_seed
            audit_seed(folder,p,z,frame)
            write(folder/'COMPLETE.json',{'status':'COMPLETE_AUDITED_SEED','units':4995})
        write(dev/f'worker{a.shard}_DONE.json',{'status':'COMPLETE_SHARD','ledger':ledger})
    except BaseException as exc:
        write(dev/f'worker{a.shard}_FAILED.json',{'status':'NOT_COMPLETE','error':repr(exc),'traceback':traceback.format_exc(),'ledger':ledger,**current});raise


if __name__=='__main__':main()
