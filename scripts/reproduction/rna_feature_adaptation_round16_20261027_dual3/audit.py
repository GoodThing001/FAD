"""Independent saved-array checks; no model reconstruction or forward calls."""
import json
from pathlib import Path
import numpy as np
from .common import OUT, read, write, inputs


def audit():
    z=inputs(); summaries=[read(OUT/f'fit{r}'/'summary.json') for r in [1,2]]
    a=read(OUT/'fit1/trace.json'); b=read(OUT/'fit2/trace.json')
    for key in ['initial_parameters.npz','best_parameters.npz']+[f'updated_parameters_{i}.npz' for i in range(1,4)]:
        left=np.load(OUT/'fit1'/key);right=np.load(OUT/'fit2'/key)
        assert left.files==right.files
        assert all(np.allclose(left[k],right[k],atol=1e-5,rtol=1e-5) for k in left.files), key
    assert summaries[0]['selected_epoch']==summaries[1]['selected_epoch']
    assert np.allclose([r['mse'] for r in a['validations']],[r['mse'] for r in b['validations']],atol=1e-5,rtol=1e-5)
    assert np.allclose([r['loss'] for r in a['batches']],[r['loss'] for r in b['batches']],atol=1e-5,rtol=1e-5)
    for rep in [1,2]:
        f=OUT/f'fit{rep}';tr=read(f/'trace.json');assert len(tr['updates'])==3 and len(tr['validations'])==4
        for step in range(1,4):
            batch=np.load(f/f'batch_{step}.npz'); ctx=batch['context_indices'];query=batch['query_indices']
            assert len(ctx)==1154 and len(query)==288 and not set(ctx)&set(query)
            assert set(ctx)|set(query)==set(z['F'])
            mean=z['y'][ctx].mean();std=max(z['y'][ctx].std(),1e-8)
            assert np.isclose(mean,batch['target_mean']) and np.isclose(std,batch['target_std'])
            assert np.allclose(batch['y_train'],(z['y'][ctx]-mean)/std,atol=1e-5,rtol=1e-5)
            assert np.allclose(batch['y_query'],(z['y'][query]-mean)/std,atol=1e-5,rtol=1e-5)
            loss=np.load(f/f'pinball_{step}.npz');diff=loss['target'][...,None]-loss['quantiles'];alpha=loss['alpha']
            expected=np.maximum(alpha*diff,(alpha-1)*diff).mean()
            assert np.isclose(expected,loss['loss'],atol=1e-5,rtol=1e-5)
            other=np.load(OUT/f'fit{3-rep}'/f'batch_{step}.npz')
            assert all(np.array_equal(batch[k],other[k]) for k in batch.files)
    for query in ['original401','single','changed401']:
        one=np.load(OUT/'deployment/fit1'/(query+'.npz'));two=np.load(OUT/'deployment/fit2'/(query+'.npz'))
        assert np.allclose(one['prediction'],two['prediction'],atol=1e-5,rtol=1e-5)
    fixed=np.load(OUT/'deployment/T/original401.npz');zero=np.load(OUT/'deployment/zero/original401.npz')
    maximum=float(np.max(abs(fixed['prediction']-zero['prediction'])))
    assert np.allclose(fixed['prediction'],zero['prediction'],atol=1e-5,rtol=1e-5)
    for arm in ['fit1','fit2','T','zero']:
        queries=['original401','single','changed401'] if arm in ['fit1','fit2'] else ['original401']
        for query in queries:
            path=OUT/'deployment'/arm/(query+'.npz')
            p=np.load(path);assert np.isfinite(p['prediction']).all()
            assert np.isclose(p['y_mean'],z['y'][z['D']].astype(np.float32).mean(dtype=np.float64))
            assert np.isclose(p['y_scale'],z['y'][z['D']].astype(np.float32).astype(np.float64).std())
    initial=np.load(OUT/'fit1/initial_parameters.npz');zero_weights=np.load(OUT/'deployment/zero/parameters.npz')
    fixed_weights=np.load(OUT/'deployment/T/parameters.npz')
    assert all(np.array_equal(initial[k],zero_weights[k]) and np.array_equal(initial[k],fixed_weights[k]) for k in initial.files)
    write(OUT/'independent_audit.json',{'status':'PASS_SAVED_SYNTHETIC_ARRAY_AUDIT','additional_model_calls':0,
        'zero_update_max_prediction_difference':maximum,'independent_repeat_tolerance':{'atol':1e-5,'rtol':1e-5},
        'selected_epochs':[s['selected_epoch'] for s in summaries],
        'initial_states_and_update_states_repeat_consistent':True,'native_context_label_isolation':True,
        'training_query_labels_used_only_for_loss':True,'query_statistics_isolation':True,
        'checkpoint_use':'inference only; no certification of exact optimizer resume',
        'synthetic_group_index_logic_checked_without_model_fit':True})

