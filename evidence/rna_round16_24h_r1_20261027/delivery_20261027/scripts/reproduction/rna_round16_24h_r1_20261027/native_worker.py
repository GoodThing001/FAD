"""Official native adaptation and bounded deployment calls, with recording hooks."""
import argparse, importlib.metadata, os, random, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from scripts.reproduction.rna_round16_24h_r1_20261027.common import (
    OUT, plan, read, write, event, reserve, complete, inputs)


def setup():
    p = plan(); sys.path.insert(0, str(ROOT / p['source_path'] / 'src'))
    import torch
    from tabicl import TabICLRegressor, FinetunedTabICLRegressor
    from tabicl.__about__ import __version__
    assert __version__ == '2.2.0'
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    seed = p['seed_mapping']['training_deployment']['derived_uint32']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(p['gpu_memory_GiB'] * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    return torch, TabICLRegressor, FinetunedTabICLRegressor


def parameters(net):
    return {key: value.detach().cpu().numpy().copy() for key, value in net.state_dict().items()}


def check_target_statistics(estimator,target,path):
    from sklearn.preprocessing import StandardScaler
    converted=np.asarray(target,dtype=np.float32)
    reference=StandardScaler().fit(converted.reshape(-1,1))
    np.savez(path,actual_mean=estimator.y_scaler_.mean_,actual_scale=estimator.y_scaler_.scale_,
             expected_mean=reference.mean_,expected_scale=reference.scale_,
             source_float64_mean=np.asarray(target,dtype=np.float64).mean())
    assert np.array_equal(estimator.y_scaler_.mean_,reference.mean_)
    assert np.array_equal(estimator.y_scaler_.scale_,reference.scale_)


def width_measurement(which):
    torch,regressor,_=setup();z=np.load(OUT/('features_canonical.npz' if which.startswith('canonical_ALL') else 'features.npz'));p=plan()
    b=read(OUT/'call_budget.json');allids=z['feature_ids'].tolist();groups=read(OUT/'groups.json')['minimum_groups']
    if which in ['P','P_chunk']:x=z['P']
    elif which=='single':x=np.column_stack([z['P'],z['extra'][:,[0]]])
    elif which=='ALL' or which.startswith('canonical_ALL'):x=np.column_stack([z['P'],z['extra']])
    elif which=='max_AF':
        selected=set().union(*(set(groups[g]) for g in b['max_AF_groups']))
        x=np.column_stack([z['P'],z['extra'][:,[i for i,k in enumerate(allids) if k in selected]]])
    else:raise ValueError(which)
    y=np.random.default_rng(202610271602).standard_normal(2004)
    folder=OUT/'widths'/which;folder.mkdir(parents=True)
    estimator=regressor(**estimator_kwargs(ROOT/p['weight_path']))
    context_key='D_contexts' if which.startswith('canonical_ALL') or which=='P_chunk' else 'width_contexts'
    predict_key='external_predicts' if which.startswith('canonical_ALL') or which=='P_chunk' else 'width_predicts'
    reserve(context_key);t=time.perf_counter();estimator.fit(x[:1603],y[:1603]);torch.cuda.synchronize()
    fit_seconds=time.perf_counter()-t;check_target_statistics(estimator,y[:1603],folder/'target_stats.npz')
    complete(context_key);settings(estimator,8)
    active=int(estimator.ensemble_generator_.X_.shape[1])
    write(folder/'context.json',{'status':'COMPLETE_CONTEXT_SYNTHETIC_LABELS','raw_width':int(x.shape[1]),
          'encoded_width':active,'context_seconds':fit_seconds,'rows':1603,'query_rows':401,'labels_source':'default_rng(202610271602) normal; no gbsa'})
    pred,cost=tracked_prediction(estimator,x[1603:],predict_key,8,folder/'prediction.npz')
    write(folder/'cost.json',{'raw_width':int(x.shape[1]),'encoded_width':active,'context_seconds':fit_seconds,**cost})
    if which=='P_chunk':
        previous=np.load(OUT/'widths/P/prediction.npz')['prediction']
        difference=float(np.max(abs(previous-pred)))
        write(folder/'execution_equivalence.json',{'max_prediction_difference':difference,'atol':1e-5,'rtol':1e-5,
              'same_inputs_targets_views_and_weights':True,'safety_factor_before':.8,'safety_factor_after':.25})
        assert np.allclose(previous,pred,atol=1e-5,rtol=1e-5)


def stats(estimator):
    result = {'y_mean': estimator.y_scaler_.mean_.copy(), 'y_scale': estimator.y_scaler_.scale_.copy(),
              'X_context': estimator.ensemble_generator_.X_.copy(), 'y_context': estimator.ensemble_generator_.y_.copy()}
    for method, preprocessor in estimator.ensemble_generator_.preprocessors_.items():
        result[method+'_mean'] = preprocessor.standard_scaler_.mean_.copy()
        result[method+'_scale'] = preprocessor.standard_scaler_.scale_.copy()
        transform = getattr(preprocessor, 'transformer_', None)
        if transform is not None and hasattr(transform, 'lambdas_'):
            result[method+'_lambdas'] = transform.lambdas_.copy()
    return result


def settings(estimator, views):
    p = plan(); assert estimator.n_estimators == views
    for key, expected in p['inference_kwargs'].items():
        assert getattr(estimator, key) == expected, (key, getattr(estimator, key), expected)
    for stage in ['COL_CONFIG', 'ROW_CONFIG', 'ICL_CONFIG']:
        config = getattr(estimator.inference_config_, stage)
        assert not config.use_amp and not config.use_fa3
    assert all(value.dtype.is_floating_point and str(value.dtype) == 'torch.float32'
               for value in estimator.model_.parameters())


def tracked_prediction(estimator, x, key, views, output):
    torch = __import__('torch'); settings(estimator, views)
    before = stats(estimator); weights_before = parameters(estimator.model_)
    parts = []; logical = 0; dtypes = []
    original_forward = estimator.model_._inference_forward
    original_batch = estimator._batch_forward
    def forward(*args, **kwargs):
        nonlocal logical
        logical += int(args[0].shape[0]); dtypes.append(str(args[0].dtype))
        return original_forward(*args, **kwargs)
    def batch(*args, **kwargs):
        value = original_batch(*args, **kwargs); parts.append(np.asarray(value).copy()); return value
    estimator.model_._inference_forward = forward; estimator._batch_forward = batch
    reserve(key); reserve('logical_prediction_views', views)
    t = time.perf_counter(); begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record()
    try:
        with torch.inference_mode():
            pred = estimator.predict(x, output_type='mean')
        end.record(); torch.cuda.synchronize()
    finally:
        estimator.model_._inference_forward = original_forward; estimator._batch_forward = original_batch
    assert logical == views and dtypes == ['torch.float32'] * views, (logical, dtypes)
    assert np.isfinite(pred).all() and pred.shape == (len(x),)
    scaled = np.concatenate(parts, axis=0)
    raw = estimator.y_scaler_.inverse_transform(scaled.reshape(-1, 1)).reshape(views, len(x))
    assert np.allclose(raw.mean(axis=0), pred, atol=1e-5, rtol=1e-5)
    after = stats(estimator); assert all(np.array_equal(before[k], after[k]) for k in before)
    weights_after = parameters(estimator.model_)
    assert all(np.array_equal(weights_before[k], weights_after[k]) for k in weights_before)
    np.savez(output, prediction=pred, raw_views=raw, scaled_views=scaled, **before)
    complete(key); complete('logical_prediction_views', views)
    return pred, {'wall_seconds': time.perf_counter() - t, 'CUDA_ms': begin.elapsed_time(end), 'logical_views': logical,
                  'input_dtypes': dtypes, 'training_statistics_unchanged': True}


def finetune(rep):
    torch, regressor, native = setup()
    import tabicl._finetune.base as base
    import tabicl._finetune.data as data
    p = plan(); z = inputs(); f = z['F']; v = z['V']; x = z['X']; y = z['y']
    if rep==3:
        feature=np.load(OUT/'features_canonical.npz');groups=read(OUT/'groups.json')['minimum_groups']
        largest=read(OUT/'call_budget.json')['max_AF_groups'];ids=feature['feature_ids'].tolist()
        selected=set().union(*(set(groups[g]) for g in largest))
        x=np.column_stack([feature['P'],feature['extra'][:,[j for j,k in enumerate(ids) if k in selected]]])
    folder = OUT / f'fit{rep}'; folder.mkdir()
    trace = {'updates': [], 'validations': [], 'batches': [], 'checkpoints': [], 'contexts': []}
    mode = {'validation': False, 'updates': 0}; initial = {}; optimizer_ref = []; current_batch = {}
    originals = {}
    original_fit = regressor.fit
    original_predict = regressor.predict
    def context(estimator, X, target, *args, **kwargs):
        key = 'internal_contexts' if mode['validation'] else 'wrapper_F_contexts'
        assert len(X) == len(f) and np.array_equal(target, y[f])
        reserve(key); t = time.perf_counter(); value = original_fit(estimator, X, target, *args, **kwargs)
        settings(estimator, 2 if mode['validation'] else 8)
        check_target_statistics(estimator,y[f],folder / f'context_stats_{len(trace["contexts"])}.npz')
        complete(key); trace['contexts'].append({'key': key, 'rows': len(X), 'wall_seconds': time.perf_counter() - t})
        return value
    def validation_predict(estimator, X, *args, **kwargs):
        assert mode['validation'] and np.array_equal(X, x[v])
        # tracked_prediction delegates to the unmodified class prediction method.
        regressor.predict = original_predict
        try:
            prediction, cost = tracked_prediction(estimator, X, 'internal_predicts', 2,
                folder / f'validation_{len(trace["validations"])}.npz')
        finally:
            regressor.predict = validation_predict
        mode['last_validation_prediction_cost'] = cost
        return prediction
    regressor.fit = context; regressor.predict = validation_predict
    kwargs = dict(p['native_kwargs'], model_path=str(ROOT / p['weight_path']), extra_regressor_kwargs=p['inference_kwargs'])
    trainer = native(**kwargs)
    original_load = trainer._load_pretrained
    def load(device):
        t = time.perf_counter(); original_load(device); torch.cuda.synchronize()
        mode['load_seconds'] = time.perf_counter() - t
        initial.update(parameters(trainer.model_)); np.savez(folder / 'initial_parameters.npz', **initial)
        trace['trainable_parameters'] = sum(a.numel() for a in trainer.model_.parameters() if a.requires_grad)
        trace['total_parameters'] = sum(a.numel() for a in trainer.model_.parameters())
        from tabicl._model.rope import RotaryEmbedding
        fixed_rope = {name+'.freqs' for name, module in trainer.model_.named_modules()
                      if isinstance(module, RotaryEmbedding) and not module.learned_freq}
        inventory = [{'name':name,'numel':value.numel(),'shape':list(value.shape),
                      'dtype':str(value.dtype),'requires_grad':value.requires_grad}
                     for name,value in trainer.model_.named_parameters()]
        fixed_names = {row['name'] for row in inventory if not row['requires_grad']}
        assert fixed_names == fixed_rope and trace['trainable_parameters'] > 0
        assert not trainer.freeze_col and not trainer.freeze_row and not trainer.freeze_icl
        trace['fixed_RoPE_parameters'] = [row for row in inventory if row['name'] in fixed_rope]
        trace['parameter_inventory'] = inventory
        write(folder/'parameter_inventory.json', {'trainable_parameters':trace['trainable_parameters'],
            'total_registered_parameters':trace['total_parameters'], 'fixed_native_RoPE':trace['fixed_RoPE_parameters'],
            'parameters':inventory,'requires_grad_modified_by_recorder':False})
        write(folder/'trace.json',trace)
    trainer._load_pretrained = load
    original_opt = base.AdamW
    def optimizer(*args, **kwargs):
        opt = original_opt(*args, **kwargs); optimizer_ref.append(opt)
        named = dict(trainer.model_.named_parameters())
        expected = {id(value) for value in named.values() if value.requires_grad}
        actual = [id(value) for group in opt.param_groups for value in group['params']]
        assert set(actual) == expected and len(actual) == len(expected)
        assert all(not any(value is fixed for group in opt.param_groups for value in group['params'])
                   for name,fixed in named.items() if not fixed.requires_grad)
        write(folder/'optimizer_inventory.json', {'optimizer':'AdamW',
            'parameter_names':[name for name,value in named.items() if id(value) in expected],
            'excluded_fixed_parameters':[name for name,value in named.items() if not value.requires_grad],
            'trainable_parameter_count':sum(value.numel() for value in named.values() if value.requires_grad),
            'optimizer_equals_native_learnable_inventory':True,'lr':opt.param_groups[0]['lr'],
            'weight_decay':opt.param_groups[0]['weight_decay'],'freeze_col':trainer.freeze_col,
            'freeze_row':trainer.freeze_row,'freeze_icl':trainer.freeze_icl})
        def before(opt, args, kwargs):
            reserve('optimizer_updates')
            assert not torch.is_grad_enabled() or all(a.grad is None or torch.isfinite(a.grad).all() for a in trainer.model_.parameters())
            mode['step_start'] = time.perf_counter(); mode['step_begin'] = torch.cuda.Event(enable_timing=True)
            mode['step_end'] = torch.cuda.Event(enable_timing=True); mode['step_begin'].record()
        def after(opt, args, kwargs):
            mode['step_end'].record(); torch.cuda.synchronize(); mode['updates'] += 1
            current = parameters(trainer.model_)
            diff = [current[k].astype(np.float64) - initial[k] for k in current]
            maximum = max(float(np.max(np.abs(d))) for d in diff)
            l2 = float(np.sqrt(sum(np.sum(d*d) for d in diff)))
            # Per-update changes are recorded; initial and selected weights are retained.
            row = {'update': mode['updates'], 'lr_used': opt.param_groups[0]['lr'], 'gradient_norm_before_clip': mode['grad_norm'],
                   'max_abs_difference_from_initial': maximum, 'l2_difference_from_initial': l2,
                   'optimizer_wall_seconds': time.perf_counter() - mode['step_start'],
                   'optimizer_CUDA_ms': mode['step_begin'].elapsed_time(mode['step_end'])}
            assert np.isfinite(l2)
            trace['updates'].append(row); complete('optimizer_updates'); write(folder / 'trace.json', trace)
        opt.register_step_pre_hook(before); opt.register_step_post_hook(after)
        return opt
    base.AdamW = optimizer
    original_clip = base.clip_grad_norm_
    def clip(*args, **kwargs):
        norm = original_clip(*args, **kwargs); mode['grad_norm'] = float(norm)
        assert np.isfinite(mode['grad_norm']); return norm
    base.clip_grad_norm_ = clip
    original_make = data._build_meta_batch
    original_split = data._split_ctx_query
    def split(target, *args, **kwargs):
        result = original_split(target, *args, **kwargs); current_batch['ctx'], current_batch['qry'] = result
        return result
    data._split_ctx_query = split
    def make(X_chunk, y_chunk, **kwargs):
        t = time.perf_counter(); result = original_make(X_chunk, y_chunk, **kwargs)
        ctx, qry = current_batch['ctx'], current_batch['qry']; mean = y_chunk[ctx].mean(); std = max(y_chunk[ctx].std(), 1e-8)
        np.savez(folder/f'meta_statistics_{len(trace["batches"])}.npz',actual_mean=result.y_scaler_mean,actual_std=result.y_scaler_std,expected_mean=mean,expected_std=std)
        assert np.isclose(result.y_scaler_mean, mean) and np.isclose(result.y_scaler_std, std)
        assert np.allclose(result.y_train.numpy(), np.broadcast_to(((y_chunk[ctx]-mean)/std), result.y_train.shape), atol=1e-5, rtol=1e-5)
        assert np.allclose(result.y_query.numpy(), np.broadcast_to(((y_chunk[qry]-mean)/std), result.y_query.shape), atol=1e-5, rtol=1e-5)
        row_identity={tuple(row[:48]):int(index) for index,row in zip(f,x[f])}
        assert len(row_identity)==len(f)
        canonical = np.array([row_identity[tuple(row[:48])] for row in X_chunk])
        assert not set(canonical) & (set(v) | set(z['Q']))
        number = len(trace['batches']) + 1
        np.savez(folder / f'batch_{number}.npz', context_indices=canonical[ctx], query_indices=canonical[qry],
                 X=result.X.numpy(), y_train=result.y_train.numpy(), y_query=result.y_query.numpy(),
                 target_mean=mean, target_std=std)
        trace['batches'].append({'number': number, 'context_rows': len(ctx), 'query_rows': len(qry),
            'views': int(result.X.shape[0]), 'preprocessing_seconds': time.perf_counter()-t, 'epoch_seed': kwargs['epoch_seed']})
        current_batch['batch'] = result; return result
    data._build_meta_batch = make
    original_loss = trainer._compute_batch_loss
    def compute(batch, model):
        captured = []
        hook = model.register_forward_hook(lambda m, a, result: captured.append(result.detach().cpu().numpy()))
        t = time.perf_counter(); begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True); begin.record()
        try:
            loss = original_loss(batch, model)
        finally:
            hook.remove()
        end.record(); torch.cuda.synchronize()
        assert len(captured) == 1 and batch.X.dtype == torch.float32 and batch.y_train.dtype == torch.float32
        quantiles = captured[0]; target = batch.y_query.detach().cpu().numpy(); alpha = np.linspace(0,1,quantiles.shape[-1]+2,dtype=np.float32)[1:-1]
        difference = target[..., None] - quantiles
        independent = np.maximum(alpha*difference, (alpha-1)*difference).mean()
        assert np.isclose(float(loss), independent, atol=1e-5, rtol=1e-5)
        np.savez(folder / f'pinball_{mode["updates"]+1}.npz', quantiles=quantiles, target=target, alpha=alpha, loss=float(loss))
        trace['batches'][-1].update(loss=float(loss), forward_seconds=time.perf_counter()-t, forward_CUDA_ms=begin.elapsed_time(end),
                                   query_labels_passed_as_context=False)
        return loss
    trainer._compute_batch_loss = compute
    original_save = trainer._save_checkpoint
    def save(**kwargs):
        t = time.perf_counter(); value = original_save(**kwargs)
        trace['checkpoints'].append({'epoch_field': kwargs['epoch'], 'actual_updates': mode['updates'],
            'is_best': kwargs['is_best'], 'directory': str(kwargs['output_dir']), 'seconds': time.perf_counter()-t})
        return value
    trainer._save_checkpoint = save
    original_validate = trainer._validate_current_model
    def validate(*args, **kwargs):
        mode['validation'] = True; t = time.perf_counter()
        try:
            result = original_validate(*args, **kwargs)
        finally:
            mode['validation'] = False
        assert np.isfinite(result.primary), 'native_validation_failed_no_retry'
        prior=mode.get('accepted_best_metric',-float('inf'))
        if result.primary > prior + p['native_kwargs']['min_delta']:
            mode['accepted_best_metric']=float(result.primary)
            np.savez(folder/'selected_pre_restore_parameters.npz',**parameters(trainer.model_))
        trace['validations'].append({'actual_updates': mode['updates'], 'primary': float(result.primary),
            'mse': float(result.secondary['mse']), 'wall_seconds': time.perf_counter()-t,
            'prediction_cost': mode['last_validation_prediction_cost']})
        if mode['updates'] == 0:
            initial_dir = folder / 'initial'; initial_dir.mkdir()
            trainer._save_checkpoint(output_dir=initial_dir, epoch=0, optimizer=optimizer_ref[0], scheduler=None,
                                     best_metric=result.primary, is_best=True, save_interval=False)
        write(folder / 'trace.json', trace); return result
    trainer._validate_current_model = validate
    reserve('native_finetunes'); started = time.perf_counter()
    trainer.fit(x[f], y[f], X_val=x[v], y_val=y[v], output_dir=folder)
    torch.cuda.synchronize(); complete('native_finetunes')
    assert 1 <= mode['updates'] <= p['native_kwargs']['epochs'] and mode['updates'] == len(trace['batches']) and len(trace['validations']) == mode['updates']+1
    assert any(r['max_abs_difference_from_initial'] > 0 for r in trace['updates']), 'no_parameter_update'
    selected = 0; best = trace['validations'][0]['primary']
    for row in trace['validations'][1:]:
        if row['primary'] > best + 1e-4:
            best = row['primary']; selected = row['actual_updates']
    restored = parameters(trainer.model_); expected = initial if selected == 0 else dict(np.load(folder / 'selected_pre_restore_parameters.npz'))
    assert all(np.array_equal(restored[k], expected[k]) for k in restored)
    np.savez(folder / 'best_parameters.npz', **restored)
    write(folder / 'summary.json', {'status':'COMPLETE_NATIVE_OUTER_TRAINING','actual_updates':mode['updates'], 'selected_epoch':selected,
        'selected_initial':selected==0,'best_validation_mse':-best,'fit_wall_seconds':time.perf_counter()-started,
        'weight_load_seconds':mode['load_seconds'],'trainable_parameters':trace['trainable_parameters'],
        'checkpoint_role':'inference only; optimizer state is not certified to match selected best weights',
        'amp_train':False,'amp_validation':False,'amp_final_context':False})
    write(folder / 'trace.json', trace)


def estimator_kwargs(checkpoint):
    p = plan()
    return dict(p['inference_kwargs'], n_estimators=8, norm_methods=['none','power'], feat_shuffle_method='latin',
        outlier_threshold=4., allow_auto_download=False, checkpoint_version='tabicl-regressor-v2-20260212.ckpt',
        device='cuda:0', random_state=p['seed_mapping']['training_deployment']['derived_uint32'], verbose=False, model_path=str(checkpoint))


def build_context(arm):
    torch, regressor, _ = setup(); z = inputs(); p = plan()
    if arm in ['fit1','fit2']:
        checkpoint = OUT / arm / 'best.ckpt'
    elif arm == 'zero':
        checkpoint = OUT / 'fit1' / 'initial' / 'best.ckpt'
    else:
        checkpoint = ROOT / p['weight_path']
    folder = OUT / 'deployment' / arm; folder.mkdir(parents=True)
    estimator = regressor(**estimator_kwargs(checkpoint)); reserve('D_contexts'); t=time.perf_counter()
    with torch.inference_mode():
        estimator.fit(z['X'][z['D']], z['y'][z['D']])
    torch.cuda.synchronize(); elapsed=time.perf_counter()-t; complete('D_contexts'); settings(estimator,8)
    check_target_statistics(estimator,z['y'][z['D']],folder/'context_stats.npz')
    t=time.perf_counter(); estimator.save(folder/'fitted.pkl',save_model_weights=True,save_training_data=True,save_kv_cache=False)
    write(folder/'context.json',{'status':'COMPLETE_D_CONTEXT','rows':1603,'checkpoint':str(checkpoint),
        'full_context_seconds':elapsed,'state_save_seconds':time.perf_counter()-t,'context_gradient_updates':0})
    np.savez(folder/'parameters.npz',**parameters(estimator.model_))


def predict(arm, query):
    torch, regressor, _ = setup(); z=inputs(); folder=OUT/'deployment'/arm
    t=time.perf_counter(); estimator=regressor.load(folder/'fitted.pkl'); torch.cuda.synchronize(); restored=time.perf_counter()-t
    x=z['changed_query'] if query=='changed401' else z['X'][z['Q']][:1 if query=='single' else 401]
    prediction,cost=tracked_prediction(estimator,x,'external_predicts',8,folder/(query+'.npz'))
    write(folder/(query+'.json'),{'status':'COMPLETE_EXTERNAL_PREDICTION','state_restore_seconds':restored,
        'query':query,'n_query':len(x),'query_labels_accepted':False,**cost})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',required=True);parser.add_argument('--rep',type=int)
    parser.add_argument('--arm');parser.add_argument('--query');parser.add_argument('--width');a=parser.parse_args()
    if a.mode=='finetune':finetune(a.rep)
    elif a.mode=='context':build_context(a.arm)
    elif a.mode=='predict':predict(a.arm,a.query)
    elif a.mode=='width':width_measurement(a.width)
    else:raise ValueError(a.mode)
