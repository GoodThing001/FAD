"""Verify saved-state recording against native preprocessing without model calls."""
from __future__ import annotations

import copy
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/tabpfn35_record_validation_20261028'
SOURCE = ROOT / 'external/tabpfn35_native_20261028/TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6/src'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['SKB_DATA_DIRECTORY'] = str(ROOT / 'external/tabpfn35_record_validation_20261028/skrub_data')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE))

import numpy as np
import torch

FORBIDDEN = []


def forbidden(*args, **kwargs):
    FORBIDDEN.append('model_or_weight_or_CUDA_operation')
    raise AssertionError('This verification allows native CPU preprocessing only')


torch.load = forbidden
torch.cuda.init = forbidden
torch.cuda._lazy_init = forbidden
import safetensors
import safetensors.torch
safetensors.safe_open = forbidden
safetensors.torch.load_file = forbidden

import tabpfn
tabpfn.TabPFNRegressor.__init__ = forbidden
tabpfn.TabPFNRegressor.fit = forbidden
tabpfn.TabPFNRegressor.predict = forbidden
tabpfn.TabPFNClassifier.__init__ = forbidden

from tabpfn.preprocessing.clean import clean_data, clean_data_transform
from tabpfn.preprocessing.configs import PreprocessorConfig, RegressorEnsembleConfig
from tabpfn.preprocessing.datamodel import FeatureModality, FeatureSchema
from tabpfn.preprocessing.pipeline_factory import create_preprocessing_pipeline
from tabpfn.preprocessing.torch.factory import create_gpu_preprocessing_pipeline
import tabpfn.inference as native
from scripts.reproduction.tabpfn35_native_recovery1_20261028 import adapters, state_record as old
from scripts.reproduction.tabpfn35_record_validation_20261028 import state_record as fixed
from scripts.reproduction.tabpfn35_record_validation_20261028.budget_contract import expected_completion, validate_limits, validate_completed_ledger


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def namespace_model(flow, z, configuration):
    x = z['P12'] if flow == 'P' else z['C12']
    cats = [] if flow == 'P' else list(range(12))
    raw_schema = FeatureSchema.from_only_categorical_indices(cats, x.shape[1])
    train = z['train']
    cleaned, ordinal, schema = clean_data(x[train], raw_schema)
    members = []
    for index, row in enumerate(configuration['ensemble_configs']):
        cfg = RegressorEnsembleConfig(
            **{k: v for k, v in row.items() if k not in ['preprocess_config', 'target_transform']},
            preprocess_config=PreprocessorConfig(**row['preprocess_config']),
            target_transform=None,
        )
        seed = 3660937517 + index
        cpu = create_preprocessing_pipeline(cfg, random_state=seed, enable_gpu_preprocessing=True)
        processed = cpu.fit_transform(cleaned, schema)
        gpu = create_gpu_preprocessing_pipeline(
            cfg, random_state=seed, enable_gpu_preprocessing=True,
            keep_fitted_cache=False, feature_schema=processed.feature_schema,
            n_train_samples=len(train),
        )
        members.append(SimpleNamespace(
            X_train=processed.X, y_train=z['labels'][train].copy(),
            feature_schema=processed.feature_schema, cpu_preprocessor=cpu,
            gpu_preprocessor=gpu,
        ))
    return SimpleNamespace(
        y_train_mean_=float(z['labels'][train].mean()),
        y_train_std_=float(z['labels'][train].std()),
        ordinal_encoder_=ordinal, inferred_feature_schema_=schema,
        executor_=SimpleNamespace(ensemble_members=members),
    ), x, cats


def check_flow(flow, z, configuration):
    folder = OUT / flow
    model, raw_x, cats = namespace_model(flow, z, configuration)
    # A context container holds real native preprocessors, never a regressor/network.
    old_error = None
    try:
        old.capture_pfn(model)
    except TypeError as exc:
        old_error = str(exc)
    fixed_state = fixed.capture_pfn(model)
    fixed.save_snapshot(folder, 'after_fit', fixed_state)
    assert not fixed.differences(fixed_state, fixed.load_snapshot(folder, 'after_fit'))

    # Exercise the actual tracing method used by the stopped execution package.
    adapters.freeze = fixed.freeze
    adapters.capture_pfn = fixed.capture_pfn
    adapter = object.__new__(adapters.PFN)
    adapter.model = model
    adapter.install_state_tracing()
    query = z['query']
    changed = np.eye(4, dtype=np.float32)[z['changed_codes']].reshape(401, 48) if flow == 'P' else np.array(list('ACGU'))[z['changed_codes']]
    variants = [('original401', raw_x[query]), ('single', raw_x[query[:1]]), ('changed401', changed)]
    reports = []
    try:
        for name, raw_query in variants:
            before = fixed.capture_pfn(model)
            fixed.save_snapshot(folder / name, 'state_before', before)
            vi, gi, di = len(adapter.validation_events), len(adapter.gpu_fit_events), len(adapter.gpu_dispatch_events)
            cleaned_query = clean_data_transform(raw_query, cat_indices=cats, ord_encoder=model.ordinal_encoder_)
            outputs = []
            for member in model.executor_.ensemble_members:
                transformed = member.cpu_preprocessor.transform(cleaned_query)
                packed = torch.as_tensor(np.concatenate([member.X_train, transformed.X]), dtype=torch.float32)
                processed, _ = native._maybe_run_gpu_preprocessing(
                    packed, gpu_preprocessor=member.gpu_preprocessor,
                    num_train_rows=len(member.X_train), feature_schema=member.feature_schema,
                )
                assert processed.device.type == 'cpu' and torch.isfinite(processed).all()
                outputs.append(processed[:len(member.X_train)].numpy().copy())
            after = fixed.capture_pfn(model)
            fixed.save_snapshot(folder / name, 'state_after', after)
            changes = fixed.differences(before, after)
            events = fixed.attach_validation_aliases(model, adapter.validation_events[vi:])
            dispatch = adapter.gpu_dispatch_events[di:]
            fit_events = adapter.gpu_fit_events[gi:]
            decision = fixed.classify_changes(before, after, changes, events, dispatch)
            fixed.save_snapshot(folder / name, 'state_differences', decision)
            fixed.save_snapshot(folder / name, 'CPU_tensor_preprocessing_training_fits', fit_events)
            write(folder / name / 'dispatch.json', dispatch)
            write(folder / name / 'validation_events.json', events)
            assert decision['training_state_isolated'], decision['unexplained_changes']
            assert len(dispatch) == 8 and all(e['training_prefix_matches_cached_X'] and not e['query_labels_passed'] for e in dispatch)
            assert fit_events and all(e['rows'] == e['expected_training_rows'] and not e['differences_from_training_baseline'] for e in fit_events)
            assert not fixed.differences(before, fixed.load_snapshot(folder / name, 'state_before'))
            assert not fixed.differences(after, fixed.load_snapshot(folder / name, 'state_after'))
            reports.append({'query': name, 'rows': len(raw_query), 'native_members': 8,
                            'differences': len(changes), 'explained_validation_metadata': len(decision['explained_execution_metadata']),
                            'unexplained_changes': 0, 'training_prefixes_checked': len(dispatch),
                            'native_torch_training_fits_checked': len(fit_events), 'snapshot_roundtrip': 'PASS'})
            np.savez_compressed(folder / name / 'transformed_training_prefixes.npz', **{f'm{i}': v for i, v in enumerate(outputs)})
        prefixes = [np.load(folder / name / 'transformed_training_prefixes.npz') for name, _ in variants]
        assert all(np.array_equal(prefixes[0][k], archive[k], equal_nan=True) for archive in prefixes[1:] for k in prefixes[0].files)

        # Fail closed for actual state changes, using the same classifier.
        before = fixed.capture_pfn(model)
        for field in ['target_mean', 'target_scale']:
            changed_state = copy.deepcopy(before)
            changed_state[field] += 0.25
            result = fixed.classify_changes(before, changed_state, fixed.differences(before, changed_state), adapter.validation_events, adapter.gpu_dispatch_events)
            assert not result['training_state_isolated']
        bad = copy.deepcopy(before)
        bad['members'][0]['X_train'][0, 0] += 0.25
        assert not fixed.classify_changes(before, bad, fixed.differences(before, bad), adapter.validation_events, adapter.gpu_dispatch_events)['training_state_isolated']
        bad = copy.deepcopy(before)
        bad['members'][0]['CPU_preprocessor']['fields']['unexplained_training_flag_'] = 1
        assert not fixed.classify_changes(before, bad, fixed.differences(before, bad), adapter.validation_events, adapter.gpu_dispatch_events)['training_state_isolated']
        if flow == 'C':
            bad = copy.deepcopy(before)
            bad['ordinal_categories'][0][0] = 'CHANGED_CATEGORY'
            assert not fixed.classify_changes(before, bad, fixed.differences(before, bad), adapter.validation_events, adapter.gpu_dispatch_events)['training_state_isolated']

        # An unsupported value or an unsupported event cannot authorize an alias.
        event = fixed.attach_validation_aliases(model, adapter.validation_events[:1])[0]
        path = event['snapshot_step_paths'][0] + 'n_added_columns_'
        unsupported = [{'path': path, 'kind': 'added', 'after': 1}]
        assert not fixed.classify_changes(before, before, unsupported, [event])['training_state_isolated']
        deferred = [{'path': path, 'kind': 'added', 'after': None}]
        assert not fixed.classify_changes(before, before, deferred, [])['training_state_isolated']

        # Trace an incorrect training prefix and ensure provenance rejects it.
        member = model.executor_.ensemble_members[0]
        contaminated = torch.as_tensor(member.X_train.copy(), dtype=torch.float32)
        contaminated[0, 0] += 0.5
        native._maybe_run_gpu_preprocessing(contaminated, gpu_preprocessor=member.gpu_preprocessor,
                                           num_train_rows=len(member.X_train), feature_schema=member.feature_schema)
        assert not adapter.gpu_dispatch_events[-1]['training_prefix_matches_cached_X']
        assert any(e['differences_from_training_baseline'] for e in adapter.gpu_fit_events[-2:])
    finally:
        native._maybe_run_gpu_preprocessing = adapter.original_gpu_dispatch
        for obj, name, value in adapter.trace_restorations:
            setattr(obj, name, value)
    return {'flow': flow, 'native_pipeline': 'actual official CPU pipeline and torch preprocessing on CPU',
            'old_capture_error_reproduced_on_native_objects': old_error,
            'variants': reports, 'training_prefix_query_invariance': 'PASS',
            'actual_training_changes_rejected': True, 'contaminated_training_prefix_rejected': True,
            'regressor_constructed': False, 'weight_files_read': False, 'model_forward_calls': 0}


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    # Directly reproduce the actual callable assumption and verify its replacement.
    builtin_method = {}.get
    assert builtin_method.__module__ is None
    try:
        old.freeze(builtin_method)
    except TypeError:
        pass
    else:
        raise AssertionError('Original module=None failure was not reproduced')
    assert fixed.freeze(builtin_method)['callable']['module'] is None
    sample = {'callable': builtin_method, 'array': np.array([1., np.nan]),
              'scalar_nan': float('nan'), 'modality': FeatureModality.NUMERICAL,
              'text': np.array(['A', 'C'], dtype=object), 'generator': np.random.default_rng(9)}
    frozen = fixed.freeze(sample)
    fixed.save_snapshot(OUT, 'actual_types_roundtrip', frozen)
    assert not fixed.differences(frozen, fixed.load_snapshot(OUT, 'actual_types_roundtrip'))
    sample['array'][0] = 7.
    assert frozen['array'][0] == 1.
    assert fixed.differences(np.array([1.], dtype=np.float32), np.array([1.], dtype=np.float64))
    assert fixed.differences(np.array([1.]), np.array([1., 2.]))
    assert not fixed.differences(float('nan'), float('nan'))
    cycle = {}; cycle['self'] = cycle
    assert fixed.freeze(cycle)['self']['cycle_reference'] == '$'

    z = np.load(ROOT / 'reports/tabpfn35_native_recovery1_20261028/synthetic_inputs.npz')
    configuration = json.loads((ROOT / 'reports/tabpfn35_native_recovery1_20261028/actions/synthetic_P/fitted_contract_actual.json').read_text(encoding='utf-8'))
    cases = [check_flow(flow, z, configuration) for flow in ['P', 'C']]

    # These are frozen identities/accounting, never fabricated scientific outputs.
    schedule = json.loads((ROOT / 'reports/tabpfn35_native_recovery1_20261028/action_schedule.json').read_text(encoding='utf-8'))
    inherited = json.loads((ROOT / 'reports/tabpfn35_native_recovery1_20261028/call_ledger.json').read_text(encoding='utf-8'))
    expected = expected_completion(schedule, inherited, ['synthetic_T'], 3)
    assert (expected['contexts_attempted'], expected['predicts_attempted'], expected['logical_views_charged']) == (221, 227, 1816)
    assert (expected['remaining_contexts'], expected['remaining_predicts'], expected['remaining_views']) == (218, 222, 1776)
    assert (expected['predicts_completed'], expected['logical_views_completed'], expected['physical_action_rows']) == (225, 1800, 221)
    assert expected['stages'] == {'synthetic': 3, 'main': 180, 'repeat': 18, 'cold': 18}
    validate_limits(expected, expected)
    validate_completed_ledger(expected, expected)
    try:
        validate_limits(expected, {'contexts_attempted': 220, 'predicts_attempted': 226, 'logical_views_charged': 1808})
    except ValueError:
        pass
    else:
        raise AssertionError('The obsolete cumulative limits were accepted')
    short = dict(expected, predicts_completed=224)
    try:
        validate_completed_ledger(expected, short)
    except ValueError:
        pass
    else:
        raise AssertionError('An incomplete prediction matrix was accepted')
    write(OUT / 'budget_contract.json', dict(expected, inherited_GPU_seconds=inherited['GPU_seconds'],
          obsolete_caps_rejected=True, incomplete_completion_rejected=True,
          additional_model_calls=0))
    assert not FORBIDDEN
    result = {'status': 'PASS_NATIVE_PREPROCESSING_CPU_RECORD_VERIFICATION',
              'fixed_source_commit': 'c70b6ef0488858d32244c52222abfc0c5be207d6',
              'scope': 'Preprocessing and recorder only; no full-model/GPU isolation claim',
              'environment': {'python': sys.version, **{k: md.version(k) for k in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'einops', 'skrub']}},
              'cases': cases, 'model_contexts': 0, 'model_predicts': 0, 'model_views': 0,
              'budget_contract': expected,
              'model_weights_loaded': False, 'CUDA_initialized': False,
              'forbidden_operations_attempted': FORBIDDEN,
              'wall_seconds': time.perf_counter() - started}
    write(OUT / 'verification.json', result)
    print(json.dumps({'status': result['status'], 'model_calls': 0, 'wall_seconds': result['wall_seconds']}))


if __name__ == '__main__':
    main()
