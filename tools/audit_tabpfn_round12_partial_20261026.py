"""Audit persisted partial predictions without fitting or predicting another model."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr,rankdata
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]
ID='tabpfn_round12_20261025'
RUN=ROOT/f'evidence/{ID}/runs/{ID}_development_random'
REPORT=ROOT/f'reports/{ID}/execution'


def main():
    assert (RUN/'FAILED').exists() and not (RUN/'DONE').exists()
    frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv')
    frozen=json.loads((ROOT/f'configs/experiments/{ID}/frozen_plan.json').read_text())
    manifest=json.loads((RUN/'run_manifest.json').read_text())
    assert manifest['canonical_data']['registry_match'] and manifest['canonical_data']['sha256'].lower()==frozen['dataset']['sha256']
    for filename in ('benchmark.py','common.py','model.py'):
        relative=f'scripts/reproduction/{ID}/{filename}'
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==manifest['source_manifest']['files'][relative]
    sites=frozen['dataset']['positions_1_based']
    codes=np.array([['ACGU'.index(s[p-1]) for p in sites] for s in frame.Sequence],dtype=np.int8)
    checked=[]
    for path in sorted((RUN/'checkpoints/cells').glob('*.json')):
        row=json.loads(path.read_text());seed=row['seed']
        train,test=train_test_split(np.arange(len(frame)),test_size=.2,random_state=seed)
        saved=pd.read_csv(path.with_suffix('.csv'),float_precision='round_trip')
        assert np.array_equal(saved.canonical_index,test) and saved.candidate_id.tolist()==frame.candidate_id.iloc[test].tolist()
        y=frame.gbsa.iloc[test].to_numpy(float);pred=saved.prediction.to_numpy(float)
        assert np.array_equal(saved.truth,y) and np.isfinite(pred).all()
        distances=np.rint(cdist(codes[test],codes[train],'hamming').min(1)*12).astype(int)
        assert np.array_equal(saved.min_train_hamming,distances)
        truth_order=np.lexsort((test,np.round(y,12)));order=np.lexsort((test,np.round(pred,12)));k=int(np.ceil(.1*len(test)))
        values={'spearman':float(pearsonr(rankdata(y),rankdata(pred))[0]),
                'top10_recall':len(set(truth_order[:k])&set(order[:k]))/k,
                'best10_regret':float(y[order[:10]].min()-y.min()),
                'mae':float(np.mean(abs(y-pred))),'rmse':float(np.sqrt(np.mean((y-pred)**2)))}
        assert all(abs(row[key]-value)<1e-9 for key,value in values.items())
        checked.append({'seed':seed,'recipe_id':row['recipe_id'],'prediction_rows':len(test),'status':'PASS'})
    assert len(checked)==19
    result={'status':'PASS_PARTIAL_NO_PERFORMANCE_CLAIM','prediction_outputs':19,
        'prediction_rows':sum(r['prediction_rows'] for r in checked),'units':checked,
        'full_development_complete':False,'planned_outputs':420,'missing_outputs':401,
        'new_model_fits':0,'new_model_predict_calls':0,'model_replay_performed':False,
        'qualification_assessed':False,'failure_evidence_preserved':True,'source_runtime_files_preserved':True}
    (REPORT/'partial_prediction_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('status','prediction_outputs','missing_outputs','new_model_predict_calls')}))


if __name__=='__main__':main()
