"""Check dynamic C12 preprocessing and the complete matrix budget on CPU."""
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.tabpfn35_record_validation_20261028 import verify_cpu as native_check
from scripts.reproduction.tabpfn35_record_validation_20261028 import state_record
import numpy as np

OUT = ROOT / 'reports/tabpfn35_vs_tabicl_greedy_20261029/command_validation'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def episode_contract():
    stages = []
    for arm in ['T', 'C']:
        for batch in range(6):
            stages.append({'arm': arm, 'known_rows': 200 + 20 * batch,
                           'contexts': 1, 'selection_predicts': int(batch < 5),
                           'own_holdout_predicts': 1})
    for evaluator, selected_by in [('T', 'C'), ('C', 'T')]:
        stages.append({'evaluator': evaluator, 'selected_by': selected_by,
                       'known_rows': 300, 'contexts': 1, 'cross_holdout_predicts': 1})
    contexts = sum(x['contexts'] for x in stages)
    predicts = sum(sum(v for k, v in x.items() if k.endswith('_predicts')) for x in stages)
    assert (contexts, predicts) == (14, 24)
    total_contexts = contexts * 33 + 4
    total_predicts = predicts * 33 + 10
    assert (total_contexts, total_predicts, total_predicts * 8) == (466, 802, 6416)
    return {'contexts_per_seed': contexts, 'predicts_per_seed': predicts,
            'views_per_seed': predicts * 8, 'main_seeds': 30, 'repeat_seeds': 3,
            'synthetic_contexts': 4, 'synthetic_predicts': 10,
            'valid_contexts': total_contexts, 'valid_predicts': total_predicts,
            'valid_views': total_predicts * 8,
            'technical_replacement_reserve': {'contexts': 2, 'predicts': 8, 'views': 64},
            'attempt_caps': {'contexts': total_contexts + 2,
                             'predicts': total_predicts + 8,
                             'views': total_predicts * 8 + 64},
            'main_batch_outputs': 30 * 2 * 5, 'main_final_arm_outputs': 30 * 2,
            'main_native_holdout_rows': 30 * 2 * 6, 'final_2x2_cells': 30 * 4,
            'virtual_returns_main': 30 * 2 * 100,
            'no_extra_cold_model_calls': True, 'stages_per_seed': stages}


def check_dynamic_preprocessing(z, configuration, pool, name):
    model, raw_x, cats = native_check.namespace_model('C', z, configuration)
    adapter = object.__new__(native_check.adapters.PFN)
    native_check.adapters.freeze = state_record.freeze
    native_check.adapters.capture_pfn = state_record.capture_pfn
    adapter.model = model
    adapter.install_state_tracing()
    changed_codes = z['codes'][pool].copy()
    changed_codes[:, 0] = (changed_codes[:, 0] + 1) % 4
    variants = [('pool', raw_x[pool]), ('holdout', raw_x[z['query']]),
                ('single', raw_x[pool[:1]]),
                ('changed_pool', np.array(list('ACGU'))[changed_codes])]
    cases = []
    training_outputs = None
    try:
        for variant, query in variants:
            folder = OUT / name / variant
            before = state_record.capture_pfn(model)
            state_record.save_snapshot(folder, 'before', before)
            vi, gi, di = len(adapter.validation_events), len(adapter.gpu_fit_events), len(adapter.gpu_dispatch_events)
            cleaned = native_check.clean_data_transform(query, cat_indices=cats, ord_encoder=model.ordinal_encoder_)
            unknown_count = sum(int((~np.isin(query[:, i], before['ordinal_categories'][i])).sum()) for i in range(12))
            output_prefixes = []
            for member in model.executor_.ensemble_members:
                transformed = member.cpu_preprocessor.transform(cleaned)
                packed = torch.as_tensor(np.concatenate([member.X_train, transformed.X]), dtype=torch.float32)
                output, _ = native_check.native._maybe_run_gpu_preprocessing(
                    packed, gpu_preprocessor=member.gpu_preprocessor,
                    num_train_rows=len(member.X_train), feature_schema=member.feature_schema)
                assert output.device.type == 'cpu' and not torch.isinf(output).any()
                assert torch.isfinite(output[:len(member.X_train)]).all()
                # Native unknown-category encoding may use NaN, which the model supports.
                assert int(torch.isnan(output[len(member.X_train):]).sum()) == unknown_count
                output_prefixes.append(output[:len(member.X_train)].numpy().copy())
            after = state_record.capture_pfn(model)
            events = state_record.attach_validation_aliases(model, adapter.validation_events[vi:])
            dispatch = adapter.gpu_dispatch_events[di:]
            fits = adapter.gpu_fit_events[gi:]
            changes = state_record.differences(before, after)
            decision = state_record.classify_changes(before, after, changes, events, dispatch)
            assert decision['training_state_isolated'], decision['unexplained_changes']
            assert len(dispatch) == 8 and all(e['training_prefix_matches_cached_X'] for e in dispatch)
            assert fits and all(e['rows'] == e['expected_training_rows'] and not e['differences_from_training_baseline'] for e in fits)
            if training_outputs is None:
                training_outputs = output_prefixes
            else:
                assert all(np.array_equal(a, b) for a, b in zip(training_outputs, output_prefixes))
            state_record.save_snapshot(folder, 'after', after)
            state_record.save_snapshot(folder, 'difference', decision)
            write(folder / 'validation_events.json', events)
            write(folder / 'dispatch.json', dispatch)
            assert not state_record.differences(before, state_record.load_snapshot(folder, 'before'))
            assert not state_record.differences(after, state_record.load_snapshot(folder, 'after'))
            cases.append({'variant': variant, 'query_rows': len(query), 'native_members': 8,
                          'unknown_raw_category_cells': unknown_count,
                          'native_query_NaNs_per_member': unknown_count,
                          'training_prefixes_checked': 8,
                          'native_torch_training_fits_checked': len(fits),
                          'unexplained_changes': 0, 'snapshot_roundtrip': 'PASS'})
    finally:
        native_check.native._maybe_run_gpu_preprocessing = adapter.original_gpu_dispatch
        for obj, key, original in adapter.trace_restorations:
            setattr(obj, key, original)
    return {'known_rows': len(z['train']), 'cases': cases,
            'training_prefix_query_invariance': True,
            'scope': 'Real native preprocessing objects on CPU; no regressor or weight loading'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = np.load(ROOT / 'reports/tabpfn35_native_recovery1_20261028/synthetic_inputs.npz')
    z = {name: archive[name].copy() for name in archive.files}
    codes = z['codes'].copy()
    codes[:200, 0] = np.where(codes[:200, 0] == 3, 2, codes[:200, 0])
    z['codes'] = codes
    z['P12'] = np.eye(4, dtype=np.float32)[codes].reshape(2004, 48)
    z['C12'] = np.array(list('ACGU'))[codes]
    z['train'] = np.arange(200)
    pool = np.arange(200, 1603)
    holdout = np.arange(1603, 2004)
    z['query'] = holdout
    configuration = json.loads((ROOT / 'reports/tabpfn35_native_recovery1_20261028/actions/synthetic_P/fitted_contract_actual.json').read_text(encoding='utf-8'))

    model200, _, cats = native_check.namespace_model('C', z, configuration)
    before = state_record.capture_pfn(model200)
    cleaned = native_check.clean_data_transform(z['C12'][pool], cat_indices=cats, ord_encoder=model200.ordinal_encoder_)
    unknown = z['C12'][pool, 0] == 'U'
    assert unknown.any() and np.all(cleaned[unknown, 0] == -1)
    assert set(before['ordinal_categories'][0]) == {'A', 'C', 'G'}
    assert not state_record.differences(before, state_record.capture_pfn(model200))

    # A fixed fixture introduces the missing base; it is not a scientific selection arm.
    first = pool[np.flatnonzero(unknown)[0]]
    returned = np.r_[first, pool[pool != first][:19]]
    assert len(set(returned)) == 20 and not set(returned) & set(holdout)
    z220 = dict(z, train=np.r_[z['train'], returned])
    model220, _, _ = native_check.namespace_model('C', z220, configuration)
    after = state_record.capture_pfn(model220)
    assert set(after['ordinal_categories'][0]) == {'A', 'C', 'G', 'U'}
    assert set(state_record.capture_pfn(model200)['ordinal_categories'][0]) == {'A', 'C', 'G'}

    cases = []
    for count, item in [(200, z), (220, z220)]:
        remaining = pool[~np.isin(pool, returned)] if count == 220 else pool
        cases.append(check_dynamic_preprocessing(item, configuration, remaining, f'known_{count}'))
    assert not native_check.FORBIDDEN
    budget = episode_contract()
    write(OUT / 'budget_contract.json', budget)
    write(OUT / 'verification.json', {
        'status': 'PASS_CPU_DYNAMIC_C12_AND_BUDGET_CONTRACT',
        'native_preprocessor_cases': cases,
        'train_200_unseen_U_maps_to_minus1': True,
        'train_220_refits_dictionary_with_U': True,
        'old_200_dictionary_unchanged': True,
        'known_training_rows_after_return': 220,
        'target_statistics_are_fixture_values_not_regressor_validation': True,
        'interface_fixture_is_not_an_acquisition_result': True,
        'budget': budget, 'model_contexts': 0, 'model_predicts': 0, 'model_views': 0,
        'weights_loaded': False, 'CUDA_initialized': False,
        'scope': 'Native preprocessing on CPU; GPU greedy replay remains unrun',
    })
    print(json.dumps({'status': 'PASS_CPU_DYNAMIC_C12_AND_BUDGET_CONTRACT',
                      'model_calls': 0, 'valid_contexts': budget['valid_contexts'],
                      'valid_predicts': budget['valid_predicts'],
                      'valid_views': budget['valid_views']}))


if __name__ == '__main__':
    main()
