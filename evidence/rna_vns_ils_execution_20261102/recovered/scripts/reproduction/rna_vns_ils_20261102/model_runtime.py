"""Single-process fixed TabICL inference; imported only by the model worker."""
import hashlib
import importlib.metadata
import random
import sys
import time
from .common import read, write, rows, require, encode
from .budget import Ledger, gpu_limit


def predict_canonical(estimator, ordered_keys, features, target_scaler, ledger, folder, torch_module):
    import numpy as np
    predictions = []
    for index, begin in enumerate(range(0, len(ordered_keys), 256)):
        ledger.tick()
        keys = ordered_keys[begin:begin+256]
        parts, observations = [], []
        original_batch = estimator._batch_forward
        original_forward = estimator.model_._inference_forward
        def batch(*args, **kwargs):
            output = original_batch(*args, **kwargs)
            parts.append(np.asarray(output).copy())
            return output
        def forward(*args, **kwargs):
            observations.append({'batch': int(args[0].shape[0]), 'dtype': str(args[0].dtype),
                                 'grad': torch_module.is_grad_enabled(), 'amp': torch_module.is_autocast_enabled('cuda')})
            return original_forward(*args, **kwargs)
        estimator._batch_forward = batch
        estimator.model_._inference_forward = forward
        ledger.charge(predicts_attempted=1, views_charged=8)
        started, cpu = time.perf_counter(), time.process_time()
        try:
            with torch_module.inference_mode():
                result = np.asarray(estimator.predict(features(keys), output_type='mean'), dtype=np.float64)
            torch_module.cuda.synchronize()
        finally:
            estimator._batch_forward = original_batch
            estimator.model_._inference_forward = original_forward
        scaled = np.concatenate(parts, axis=0)
        raw = target_scaler.inverse_transform(scaled.reshape(-1, 1)).reshape(8, len(keys))
        require(scaled.shape == (8, len(keys)) and sum(r['batch'] for r in observations) == 8, 'NATIVE_EIGHT_VIEWS')
        require(all(r['dtype'] == 'torch.float32' and not r['grad'] and not r['amp'] for r in observations), 'FP32_INFERENCE_CONTRACT')
        require(np.isfinite(result).all() and np.allclose(raw.mean(axis=0), result, atol=1e-5, rtol=1e-5), 'NATIVE_MEAN_MISMATCH')
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f'{index:04d}.npz', keys=np.asarray(keys, dtype=np.uint32), prediction=result,
                            raw_views=raw, scaled_views=scaled)
        write(folder / f'{index:04d}_cost.json', {'rows': len(keys), 'wall_seconds': time.perf_counter()-started,
              'CPU_seconds': time.process_time()-cpu, 'observations': observations})
        ledger.charge(predicts_completed=1, views_completed=8)
        predictions.extend(result.tolist())
    return predictions


def execute(task, cfg, identity_root):
    body_wall, body_cpu = time.perf_counter(), time.process_time()
    import numpy as np
    started = read(task / 'started.json')['started_unix']
    ledger = Ledger(task / 'call_ledger.json', started)
    require(not any(ledger.values.values()), 'MODEL_ATTEMPT_ALREADY_USED')
    spec = read(cfg / 'scorer.json')['TabICL']
    for relative, expected in read(cfg / 'source_identity.json')['files'].items():
        require(hashlib.sha256((identity_root / relative).read_bytes()).hexdigest() == expected, 'OFFICIAL_SOURCE_IDENTITY')
    weight = identity_root / spec['weight_path']
    require(hashlib.sha256(weight.read_bytes()).hexdigest() == spec['weight_sha256'], 'OFFICIAL_WEIGHT_IDENTITY')
    sys.path.insert(0, str(identity_root / spec['source_path'] / 'src'))
    import torch
    from tabicl import TabICLRegressor
    from tabicl.__about__ import __version__
    require(__version__ == '2.2.0', 'TABICL_VERSION')
    require({k: importlib.metadata.version(k) for k in spec['numeric_environment']} == spec['numeric_environment'], 'NUMERIC_ENVIRONMENT')
    require(torch.cuda.is_available(), 'CUDA_REQUIRED')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    free, total = torch.cuda.mem_get_info(0)
    limit = gpu_limit(total/2**30, free/2**30)
    torch.cuda.set_per_process_memory_fraction(limit*2**30/total, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(20261030)
    np.random.seed(20261030)
    torch.manual_seed(20261030)
    torch.cuda.manual_seed_all(20261030)
    frame = rows(task / 'D0_training.csv')
    require([r['candidate_id'] for r in frame] == sorted(r['candidate_id'] for r in frame), 'TRAINING_ORDER')
    require(len(frame) == 2004, 'TRAINING_ROWS')
    keys = [encode(r['code']) for r in frame]
    query = [int(r['key']) for r in rows(task / 'candidate_pool.csv')]
    require(query == sorted(set(query)) and len(query) == 153137, 'CANONICAL_QUERY_SET')
    def features(values):
        numbers = np.asarray(values, dtype=np.uint32)
        encoded = ((numbers[:, None] >> np.arange(22, -1, -2, dtype=np.uint32)) & 3).astype(np.uint8)
        return np.eye(4, dtype=np.float32)[encoded].reshape(-1, 48)
    estimator = TabICLRegressor(**spec['inference_kwargs'], n_estimators=8,
         norm_methods=['none', 'power'], feat_shuffle_method='latin', outlier_threshold=4.,
         allow_auto_download=False, checkpoint_version='tabicl-regressor-v2-20260212.ckpt',
         device='cuda:0', random_state=20261030, verbose=False, model_path=str(weight))
    ledger.model_started = time.time()
    ledger.charge(model_loads_attempted=1)
    estimator._resolve_device()
    estimator._load_model()
    estimator.model_.eval()
    require(all(p.dtype == torch.float32 for p in estimator.model_.parameters()), 'WEIGHT_PRECISION')
    versions = [(n, p._version) for n, p in estimator.model_.named_parameters()]
    ledger.charge(model_loads_completed=1)
    estimator._load_model = lambda: None
    y = np.asarray([float(r['gbsa']) for r in frame], dtype=np.float64)
    ledger.charge(contexts_attempted=1)
    estimator.fit(features(keys), y)
    torch.cuda.synchronize()
    expected_labels = y.astype(np.float32).astype(np.float64)
    require(np.allclose(estimator.y_scaler_.mean_, [expected_labels.mean()], atol=1e-12, rtol=1e-12), 'TARGET_MEAN_MISMATCH')
    require(np.allclose(estimator.y_scaler_.scale_, [expected_labels.std() or 1.], atol=1e-12, rtol=1e-12), 'TARGET_SCALE_MISMATCH')
    ledger.charge(contexts_completed=1)
    np.savez_compressed(task / 'training_context.npz', keys=np.asarray(keys, dtype=np.uint32), labels=y,
                        candidate_id=np.asarray([r['candidate_id'] for r in frame]),
                        target_mean=estimator.y_scaler_.mean_, target_scale=estimator.y_scaler_.scale_)
    before = (estimator.y_scaler_.mean_.copy(), estimator.y_scaler_.scale_.copy())
    result = predict_canonical(estimator, query, features, estimator.y_scaler_, ledger, task / 'prediction_blocks', torch)
    require(np.array_equal(before[0], estimator.y_scaler_.mean_) and np.array_equal(before[1], estimator.y_scaler_.scale_), 'TRAINING_STATISTICS_CHANGED')
    require(versions == [(n, p._version) for n, p in estimator.model_.named_parameters()], 'WEIGHTS_CHANGED')
    require(all(p.grad is None for p in estimator.model_.parameters()), 'UNEXPECTED_GRADIENT')
    np.savez_compressed(task / 'predictions.npz', keys=np.asarray(query, dtype=np.uint32), prediction=np.asarray(result, dtype=np.float64))
    write(task / 'model_complete.json', {'GPU_name': torch.cuda.get_device_name(0), 'GPU_limit_GiB': limit,
          'model_loads': 1, 'contexts': 1, 'ledger': ledger.values,
          'weight_updates': 0, 'query_rows': len(query), 'R_predictions': 0,
          'GPU_total_GiB': total/2**30, 'GPU_free_at_admission_GiB': free/2**30,
          'Torch_peak_allocated_GiB': torch.cuda.max_memory_allocated()/2**30,
          'Torch_peak_reserved_GiB': torch.cuda.max_memory_reserved()/2**30,
          'body_CPU_seconds': time.process_time()-body_cpu, 'body_wall_seconds': time.perf_counter()-body_wall,
          'scope': 'model worker body; per-block costs are nested; interpreter startup not independently metered'})
