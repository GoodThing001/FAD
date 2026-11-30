"""Derive the remaining valid matrix and inherited attempt accounting."""


def expected_completion(schedule, inherited, reused_ids, prior_physical_actions):
    remaining = [spec for key, spec in schedule.items() if key not in reused_ids]
    if not set(reused_ids) <= set(schedule):
        raise ValueError('Reused actions must belong to the frozen valid matrix')
    n_contexts = len(remaining)
    n_predicts = sum(3 if spec['stage'] == 'synthetic' else 1 for spec in remaining)
    n_views = n_predicts * 8
    return {
        'valid_contexts': len(schedule),
        'valid_predicts': sum(3 if spec['stage'] == 'synthetic' else 1 for spec in schedule.values()),
        'remaining_contexts': n_contexts,
        'remaining_predicts': n_predicts,
        'remaining_views': n_views,
        'contexts_attempted': inherited['contexts_attempted'] + n_contexts,
        'contexts_completed': inherited['contexts_completed'] + n_contexts,
        'predicts_attempted': inherited['predicts_attempted'] + n_predicts,
        'predicts_completed': inherited['predicts_completed'] + n_predicts,
        'logical_views_charged': inherited['logical_views_charged'] + n_views,
        'logical_views_completed': inherited['logical_views_completed'] + n_views,
        'physical_action_rows': prior_physical_actions + n_contexts,
        'stages': {stage: sum(s['stage'] == stage for s in schedule.values())
                   for stage in ['synthetic', 'main', 'repeat', 'cold']},
    }


def validate_limits(expected, limits):
    for key in ['contexts_attempted', 'predicts_attempted', 'logical_views_charged']:
        if limits[key] != expected[key]:
            raise ValueError(f'{key}: frozen {limits[key]} != required {expected[key]}')


def validate_completed_ledger(expected, actual):
    for key in ['contexts_attempted', 'contexts_completed', 'predicts_attempted',
                'predicts_completed', 'logical_views_charged', 'logical_views_completed']:
        if actual[key] != expected[key]:
            raise ValueError(f'{key}: actual {actual[key]} != expected {expected[key]}')
