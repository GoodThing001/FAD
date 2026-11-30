"""Saved-array audit; no model loading or forward calls."""
import csv,io,json,sqlite3
import numpy as np
from .common import write


def audit_seed(folder,plan,z,frame):
    from .background_worker import metrics
    split=json.loads((folder/'split.json').read_text(encoding='utf-8'));tr=np.array(split['train']);te=np.array(split['test']);y=frame.gbsa.to_numpy(float)[te]
    assert np.array_equal(y,split['truth']) and frame.candidate_id.iloc[te].tolist()==split['candidate_id']
    expected={'T0'}|{f'ADD_{j:04d}' for j in range(4946)}|{f'DROP_P_{j:02d}' for j in range(48)}
    db=sqlite3.connect(folder/'predictions.sqlite');assert {r[0] for r in db.execute('SELECT unit FROM units')}==expected
    rows=db.execute('SELECT * FROM units');base=None;count=0;inherited=0;P=z['P'];filtered=P[:,np.ptp(P[tr],axis=0)!=0]
    distance=np.min(np.sum(z['codes'][te,None,:]!=z['codes'][tr][None,:,:],axis=2),axis=1)
    assert np.array_equal(distance,split['min_train_hamming'])
    distance_stream=(folder/'distance_metrics.csv').open('x',encoding='utf-8',newline='')
    fields=['seed','phase','unit','distance','n','spearman','top10_recall','best10_regret','mae','rmse','status']
    distance_writer=csv.DictWriter(distance_stream,fieldnames=fields);distance_writer.writeheader()
    baseline=db.execute("SELECT prediction FROM units WHERE unit='T0'").fetchone()[0];base=np.load(io.BytesIO(baseline))['prediction']
    for unit,kind,feature,state,blob,stored,cost,identifiable in rows:
        assert state in ['COMPLETE','INHERITED_IDENTICAL_PIPELINE']
        value=np.load(io.BytesIO(blob));pred=value['prediction'];raw=value['raw_views'];assert raw.shape==(8,len(te))
        assert pred.shape==y.shape and np.isfinite(pred).all() and np.isfinite(raw).all() and np.allclose(raw.mean(0),pred,atol=1e-6,rtol=1e-6)
        calculated=metrics(y,pred,te);saved=json.loads(stored)
        assert all(np.isclose(calculated[k],saved[k],atol=1e-10,rtol=1e-10) for k in calculated)
        if not identifiable:
            assert state=='INHERITED_IDENTICAL_PIPELINE'
            if kind=='add':x=np.column_stack([P,z['extra'][:,[int(unit[4:])]]])
            else:x=np.delete(P,int(feature),axis=1)
            assert np.array_equal(x[:,np.ptp(x[tr],axis=0)!=0],filtered) and np.array_equal(pred,base);inherited+=1
        for d in sorted(set(distance)):
            mask=distance==d;n=int(mask.sum());result=metrics(y[mask],pred[mask],te[mask]) if n>=20 else {}
            distance_writer.writerow({'seed':split['seed'],'phase':split['phase'],'unit':unit,'distance':int(d),'n':n,
              **result,'status':'DESCRIPTIVE' if n>=20 else 'TOO_FEW_QUERY_ROWS'})
        count+=1
    distance_stream.close();db.close();write(folder/'array_audit.json',{'status':'PASS_SAVED_ARRAYS','units':count,'inherited_exact_inputs':inherited,
      'train_test_indices_and_candidate_truth':True,'view_mean_and_five_metrics':True,'model_calls':0})
