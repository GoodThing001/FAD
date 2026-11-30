"""Frozen native regression with categorical-width and state instrumentation."""
import gc
import importlib.metadata as metadata
from pathlib import Path
import sys
import time

import numpy as np

from scripts.reproduction.tabpfn35_native_recovery2_20261028.adapters import PFN as StateRecorder
from scripts.reproduction.tabpfn35_native_recovery2_20261028.common import plain
from scripts.reproduction.spearman_relations_20261109_r1.protocol import digest
from .protocol import write


class TabPFN(StateRecorder):
    def __init__(self, plan, torch, seed, folder, width):
        self.t = torch
        self.folder = Path(folder)
        self.flow = 'categorical'
        self.width = int(width)
        self.timings = {}
        self.hooks = []
        self.forward_observations = []
        self.trace_installed = False
        spec = plan['TabPFN']
        identity = Path(plan['identity_root'])
        weight = identity / spec['weight_path']
        assert metadata.version('tabpfn') == spec['package_version']
        source = identity / spec['source_path'] / 'src'
        sys.path.insert(0, str(source))
        import tabpfn
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        assert Path(tabpfn.__file__).resolve().is_relative_to(source.resolve())
        self.model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V3_5, model_path=str(weight), n_estimators=8,
            inference_precision=torch.float32, fit_mode='fit_preprocessors',
            tuning_config=None, random_state=int(seed),
            categorical_features_indices=list(range(self.width)), device='cuda:0',
            n_preprocessing_jobs=1, show_progress_bar=False)
        self.source = dict(package='tabpfn', version=metadata.version('tabpfn'),
                           module_file=tabpfn.__file__, software_commit=spec['software_commit'],
                           weight_path=str(weight), kwargs=plain(self.model.get_params()))
        initialize = self.model._initialize_model_variables
        def initialize_recorded(*args, **kwargs):
            from scripts.reproduction.tabpfn35_native_recovery2_20261028.adapters import parameter_record
            started = time.perf_counter()
            result = initialize(*args, **kwargs)
            torch.cuda.synchronize()
            self.timings['weight_initialize_seconds'] = time.perf_counter()-started
            self.initial_parameters = parameter_record(self.model.models_)
            return result
        self.model._initialize_model_variables = initialize_recorded
        preprocess = self.model._initialize_dataset_preprocessing
        def preprocessing_recorded(*args, **kwargs):
            started = time.perf_counter()
            result = preprocess(*args, **kwargs)
            self.validated_y = np.asarray(result[2]).copy()
            self.timings['input_and_dataset_preprocessing_seconds'] = time.perf_counter()-started
            return result
        self.model._initialize_dataset_preprocessing = preprocessing_recorded

    def fit(self, x, y):
        from tabpfn.preprocessing.datamodel import FeatureModality
        started = time.perf_counter()
        self.model.fit(x, y)
        self.t.cuda.synchronize()
        self.timings['fit_including_load_preprocess_context_seconds'] = time.perf_counter()-started
        model = self.model
        categorical = model.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)
        categories = model.ordinal_encoder_.named_transformers_['encoder'].categories_
        actual = dict(categorical_indices=categorical, schema=plain(model.inferred_feature_schema_),
                      categories=[v.tolist() for v in categories],
                      expanded_inference_config=plain(model.inference_config_),
                      ensemble_configs=plain(model.ensemble_configs_), n_estimators=model.n_estimators_,
                      precision=str(model.forced_inference_dtype_), autocast=model.use_autocast_,
                      parameter_dtypes=sorted({str(p.dtype) for m in model.models_ for p in m.parameters()}),
                      fit_mode=model.fit_mode, tuning_config=plain(model.tuning_config),
                      target_mean=float(model.y_train_mean_), target_scale=float(model.y_train_std_),
                      validated_target_dtype=str(self.validated_y.dtype), source=self.source,
                      expected_mean=float(self.validated_y.mean()),
                      expected_scale=float(self.validated_y.std())+1e-20)
        write(self.folder/'fitted_contract_actual.json', actual)
        np.savez_compressed(self.folder/'validated_training_y.npz', y=self.validated_y)
        assert categorical == list(range(self.width))
        assert len(categories) == self.width
        assert all(set(c) == set(x[:, i]) for i, c in enumerate(categories))
        assert model.n_estimators_ == 8 and model.forced_inference_dtype_ == self.t.float32
        assert all(p.dtype == self.t.float32 for m in model.models_ for p in m.parameters())
        assert not model.use_autocast_ and model.fit_mode == 'fit_preprocessors' and model.tuning_config is None
        assert not model.average_before_softmax and getattr(model, 'ensemble_softmax_temperature_', 1.) == 1.
        assert np.isclose(actual['target_mean'], actual['expected_mean'], atol=1e-12, rtol=1e-12)
        assert np.isclose(actual['target_scale'], actual['expected_scale'], atol=1e-12, rtol=1e-12)
        self.statistics = actual
        self.parameter_versions = [p._version for m in model.models_ for p in m.parameters()]
        self.install_state_tracing()
        self.trace_installed = True
        def forward_observation(module, args, kwargs):
            dtypes = []
            def collect(value):
                if isinstance(value, self.t.Tensor) and value.is_floating_point():
                    dtypes.append(str(value.dtype))
                elif isinstance(value, dict):
                    for part in value.values(): collect(part)
                elif isinstance(value, (list, tuple)):
                    for part in value: collect(part)
            collect(args)
            collect(kwargs)
            self.forward_observations.append(dict(float_input_dtypes=sorted(set(dtypes)),
                grad_enabled=self.t.is_grad_enabled(), autocast_enabled=self.t.is_autocast_enabled('cuda')))
        for member in model.models_:
            self.hooks.append(member.register_forward_pre_hook(forward_observation, with_kwargs=True))
        return self

    def predict_recorded(self, x, folder):
        native = self.model.predict
        timing = {}
        def timed(*args, **kwargs):
            first, last = self.t.cuda.Event(enable_timing=True), self.t.cuda.Event(enable_timing=True)
            cpu, started = time.process_time(), time.perf_counter()
            first.record()
            result = native(*args, **kwargs)
            last.record()
            self.t.cuda.synchronize()
            timing.update(model_predict_seconds=time.perf_counter()-started,
                          model_predict_CPU_seconds=time.process_time()-cpu,
                          model_predict_CUDA_seconds=first.elapsed_time(last)/1000)
            return result
        self.model.predict = timed
        started = time.perf_counter()
        try:
            prediction = super().predict(x, Path(folder))
        finally:
            self.model.predict = native
        timing['prediction_record_total_seconds'] = time.perf_counter()-started
        timing['record_and_validation_seconds'] = timing['prediction_record_total_seconds']-timing['model_predict_seconds']
        assert self.parameter_versions == [p._version for m in self.model.models_ for p in m.parameters()]
        return prediction, timing

    def cleanup(self):
        if self.trace_installed:
            super().close()
            self.trace_installed = False
        self.model = None
        gc.collect()
        self.t.cuda.empty_cache()


def verify_assets(plan):
    spec = plan['TabPFN']
    path = Path(plan['identity_root'])/spec['weight_path']
    assert digest(path) == spec['weight_sha256'], 'frozen_weight_identity'
    return dict(weight=str(path), source_commit=spec['software_commit'],
                package_version=metadata.version('tabpfn'), weight_identity='PASS')
