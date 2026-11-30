"""Saved-array checks for the one remaining fit; no repeat is synthesized."""
import numpy as np
from .common import OUT,read,write,inputs


def audit():
    z=inputs();folder=OUT/'fit1';trace=read(folder/'trace.json');summary=read(folder/'summary.json')
    inventory=read(folder/'parameter_inventory.json');optimizer=read(folder/'optimizer_inventory.json')
    assert optimizer['optimizer_equals_native_learnable_inventory']
    assert set(optimizer['parameter_names'])=={r['name'] for r in inventory['parameters'] if r['requires_grad']}
    assert set(optimizer['excluded_fixed_parameters'])=={r['name'] for r in inventory['fixed_native_RoPE']}
    initial=np.load(folder/'initial_parameters.npz');previous={k:initial[k] for k in initial.files};changed=[]
    assert len(trace['updates'])==3 and len(trace['validations'])==4
    for step in range(1,4):
        b=np.load(folder/f'batch_{step}.npz');ctx=b['context_indices'];query=b['query_indices']
        assert len(ctx)==1154 and len(query)==288 and not set(ctx)&set(query)
        assert set(ctx)|set(query)==set(z['F'])
        mean=z['y'][ctx].mean();std=max(z['y'][ctx].std(),1e-8)
        assert np.isclose(mean,b['target_mean']) and np.isclose(std,b['target_std'])
        assert np.allclose(b['y_train'],(z['y'][ctx]-mean)/std,atol=1e-5,rtol=1e-5)
        assert np.allclose(b['y_query'],(z['y'][query]-mean)/std,atol=1e-5,rtol=1e-5)
        loss=np.load(folder/f'pinball_{step}.npz');diff=loss['target'][...,None]-loss['quantiles'];alpha=loss['alpha']
        assert np.isclose(np.maximum(alpha*diff,(alpha-1)*diff).mean(),loss['loss'],atol=1e-5,rtol=1e-5)
        state=np.load(folder/f'updated_parameters_{step}.npz')
        changed.append(any(not np.array_equal(previous[k],state[k]) for k in state.files))
        for row in inventory['fixed_native_RoPE']:assert np.array_equal(state[row['name']],initial[row['name']])
        previous={k:state[k] for k in state.files}
    best_epoch=0;best_metric=trace['validations'][0]['primary']
    for row in trace['validations'][1:]:
        if row['primary']>best_metric+1e-4:best_epoch=row['actual_updates'];best_metric=row['primary']
    assert best_epoch==summary['selected_epoch']
    for number,row in enumerate(trace['validations']):
        pred=np.load(folder/f'validation_{number}.npz')['prediction']
        assert np.isclose(np.mean((pred-z['y'][z['V']])**2),row['mse'],atol=1e-10,rtol=1e-10)
    best=np.load(folder/'best_parameters.npz');expected=initial if best_epoch==0 else np.load(folder/f'updated_parameters_{best_epoch}.npz')
    assert all(np.array_equal(best[k],expected[k]) for k in best.files)
    fixed=np.load(OUT/'deployment/T/original401.npz');zero=np.load(OUT/'deployment/zero/original401.npz')
    assert np.allclose(fixed['prediction'],zero['prediction'],atol=1e-5,rtol=1e-5)
    for arm in ['fit1','T','zero']:
        weights=np.load(OUT/'deployment'/arm/'parameters.npz')
        source=best if arm=='fit1' else initial
        assert all(np.array_equal(weights[k],source[k]) for k in source.files)
        for path in (OUT/'deployment'/arm).glob('*.npz'):
            if path.name=='parameters.npz':continue
            p=np.load(path);assert np.isfinite(p['prediction']).all()
            assert np.allclose(p['raw_views'].mean(axis=0),p['prediction'],atol=1e-5,rtol=1e-5)
            assert np.isclose(p['y_mean'],z['y'][z['D']].mean())
            assert np.isclose(p['y_scale'],z['y'][z['D']].std())
    write(OUT/'independent_array_audit.json',{'status':'PASS_AVAILABLE_SAVED_ARRAY_CHECKS_NO_INDEPENDENT_REPEAT',
        'full_technical_feasibility':'NOT_ESTABLISHED_NO_INDEPENDENT_REPEAT','additional_model_calls':0,
        'optimizer_calls':3,'nonzero_learning_rate_optimizer_calls':sum(r['lr_used']>0 for r in trace['updates']),
        'per_step_parameter_changed':changed,'steps_with_parameter_change':sum(changed),'fixed_RoPE_unchanged':True,
        'optimizer_inventory_matches_native_learnable_parameters':True,'selected_epoch':best_epoch,
        'zero_update_max_abs_difference':float(np.max(abs(fixed['prediction']-zero['prediction']))),
        'independent_repeat':'NOT_EXECUTED_NATIVE_ATTEMPT_BUDGET_EXHAUSTED','training_query_isolation':True,
        'checkpoint_role':'inference only; optimizer continuation not certified'})
