"""Predeclared independent same-split replays and six full native repeats."""
import io,json,time,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .formal_fixed import ROOT,OUT,DEV,CFG,Runtime,SeedRun,write
from .native_adapter import adapt


def main():
    plan=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'));feature=np.load(ROOT/plan['feature_cache'])
    frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv');runtime=Runtime(plan);folder=OUT/'post_replay';folder.mkdir()
    ledger={'fixed_contexts':0,'fixed_predicts':0,'zero_contexts':0,'zero_predicts':0,'native_repeats':0,'additional_views':0};write(folder/'call_ledger.json',ledger)
    recipes=pd.read_csv(OUT/'recipes.csv').fillna('').set_index('recipe_id');groups=json.loads((OUT/'groups.json').read_text(encoding='utf-8'));index={k:i for i,k in enumerate(feature['feature_ids'].tolist())}
    def raw(ids):
        pnames=groups['P_columns'];p={k:i for i,k in enumerate(pnames)}
        return np.column_stack([feature['P'][:,[p[k] for k in ids if k in p]],feature['extra'][:,[index[k] for k in ids if k in index]]])
    import sqlite3
    result=[]
    for seed in plan['audit_seeds']:
        if time.time()>plan['deadline_unix']:raise TimeoutError('24h_post_deadline')
        seedfolder=DEV/'seeds'/str(seed);split=json.loads((seedfolder/'split.json').read_text());train=np.array(split['train']);test=np.array(split['test'])
        selected=json.loads((seedfolder/'feature_selection.json').read_text())['selected_columns'];db=sqlite3.connect(seedfolder/'predictions.sqlite')
        for unit in plan['audit_fixed_units'][str(seed)]:
            ids=selected if unit=='TF' else recipes.loc[unit,'feature_ids'].split('|')
            old=np.load(io.BytesIO(db.execute('SELECT prediction FROM units WHERE unit=?',(unit,)).fetchone()[0]))
            ledger['fixed_contexts']+=1;ledger['fixed_predicts']+=1;ledger['additional_views']+=8;write(folder/'call_ledger.json',ledger)
            prediction,views,cost=runtime.run(raw(ids),frame.gbsa.to_numpy(float),train,test,seed)
            difference=float(np.max(abs(prediction-old['prediction'])));np.savez_compressed(folder/f'{seed}_{unit}.npz',prediction=prediction,raw_views=views,canonical_index=test)
            write(folder/f'{seed}_{unit}.json',{'max_difference':difference,'cost':cost,'atol':1e-5,'rtol':1e-5})
            assert np.allclose(prediction,old['prediction'],atol=1e-5,rtol=1e-5)
        # The original generic checkpoint is the validated zero-update state.
        ledger['zero_contexts']+=1;ledger['zero_predicts']+=1;ledger['additional_views']+=8;write(folder/'call_ledger.json',ledger)
        prediction,views,cost=runtime.run(feature['P'],frame.gbsa.to_numpy(float),train,test,seed)
        baseline=np.load(io.BytesIO(db.execute("SELECT prediction FROM units WHERE unit='T0'").fetchone()[0]))['prediction']
        assert np.allclose(prediction,baseline,atol=1e-5,rtol=1e-5)
        np.savez_compressed(folder/f'{seed}_zero.npz',prediction=prediction,raw_views=views,canonical_index=test)
        ledger['native_repeats']+=1;write(folder/'call_ledger.json',ledger)
        phase='random' if seed in plan['random_seeds'] else 'group'
        replay_plan=dict(plan,model_phase_deadline_unix=plan['deadline_unix'])
        prediction,views,cost=adapt(runtime,frame,feature['P'],train,test,seed,phase,folder/f'{seed}_A0_repeat',replay_plan)
        baseline=np.load(io.BytesIO(db.execute("SELECT prediction FROM units WHERE unit='A0'").fetchone()[0]))['prediction']
        np.savez_compressed(folder/f'{seed}_A0_repeat.npz',prediction=prediction,raw_views=views,canonical_index=test)
        assert np.allclose(prediction,baseline,atol=1e-5,rtol=1e-5)
        first=json.loads((seedfolder/'A0_native/fit1/trace.json').read_text());again=json.loads((folder/f'{seed}_A0_repeat/fit1/trace.json').read_text())
        assert len(first['updates'])==len(again['updates'])
        assert np.allclose([x['mse'] for x in first['validations']],[x['mse'] for x in again['validations']],atol=1e-5,rtol=1e-5)
        a=json.loads((seedfolder/'A0_native/fit1/summary.json').read_text());b=json.loads((folder/f'{seed}_A0_repeat/fit1/summary.json').read_text());assert a['selected_epoch']==b['selected_epoch']
        result.append({'seed':seed,'native_max_prediction_difference':float(np.max(abs(prediction-baseline))),'selected_epoch':a['selected_epoch']});db.close()
    assert ledger['fixed_contexts']==24 and ledger['zero_contexts']==6 and ledger['native_repeats']==6
    write(folder/'independent_model_replay.json',{'status':'PASS','results':result,'ledger':ledger,'tolerance':{'atol':1e-5,'rtol':1e-5}})


if __name__=='__main__':main()
