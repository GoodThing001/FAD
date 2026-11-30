"""Paired descriptive validation and preregistered external-test intervals."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, pearsonr

ARMS = ('A', 'B', 'C')
METRICS = ('spearman', 'mae', 'rmse')
CONTRASTS = {'B-A': ('B', 'A'), 'C-B': ('C', 'B'), 'C-A': ('C', 'A')}


def metrics(truth, prediction):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    assert truth.ndim == prediction.ndim == 1 and truth.shape == prediction.shape and len(truth) >= 3
    assert np.isfinite(truth).all() and np.isfinite(prediction).all()
    correlation = float(pearsonr(rankdata(truth), rankdata(prediction)).statistic)
    error = prediction - truth
    return {'spearman': correlation, 'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.mean(error**2)))}


def paired_bootstrap(truth, predictions, draws=10000, seed=2026103005):
    truth = np.asarray(truth, float)
    assert len(truth) >= 3
    indices = np.random.Generator(np.random.PCG64(seed)).integers(0, len(truth), size=(draws, len(truth)))
    output = np.empty((draws, 3, 3), dtype=np.float64)
    for begin in range(0, draws, 250):
        sample = indices[begin:begin+250]
        y = truth[sample]
        y_rank = rankdata(y, axis=1)
        y_rank -= y_rank.mean(axis=1, keepdims=True)
        for a, name in enumerate(ARMS):
            p = np.asarray(predictions[name], float)[sample]
            p_rank = rankdata(p, axis=1)
            p_rank -= p_rank.mean(axis=1, keepdims=True)
            denominator = np.sqrt(np.sum(y_rank*y_rank, axis=1)*np.sum(p_rank*p_rank, axis=1))
            with np.errstate(invalid='ignore', divide='ignore'):
                output[begin:begin+len(sample), a, 0] = np.sum(y_rank*p_rank, axis=1)/denominator
            output[begin:begin+len(sample), a, 1] = np.mean(np.abs(p-y), axis=1)
            output[begin:begin+len(sample), a, 2] = np.sqrt(np.mean((p-y)**2, axis=1))
    return output


def external_summary(truth, predictions, draws=10000, seed=2026103005, minimum_valid=9500):
    point = {name: metrics(truth, predictions[name]) for name in ARMS}
    samples = paired_bootstrap(truth, predictions, draws, seed)
    valid = np.isfinite(samples).all(axis=(1, 2))
    kept = samples[valid]
    assert len(kept), 'NO_VALID_BOOTSTRAP'
    for a, name in enumerate(ARMS):
        point[name]['CI95'] = {metric: np.quantile(kept[:, a, j], [.025, .975]).tolist() for j, metric in enumerate(METRICS)}
    comparisons = {}
    for contrast, (new, old) in CONTRASTS.items():
        difference = kept[:, ARMS.index(new)] - kept[:, ARMS.index(old)]
        comparisons[contrast] = {}
        for j, metric in enumerate(METRICS):
            comparisons[contrast][metric] = {'mean': point[new][metric] - point[old][metric],
                'CI95': np.quantile(difference[:, j], [.025, .975]).tolist(),
                'CI97_5': np.quantile(difference[:, j], [.0125, .9875]).tolist()}
    formal = {}
    for contrast in ('B-A', 'C-B'):
        interval = comparisons[contrast]['spearman']['CI97_5']
        formal[contrast] = ('UNSTABLE_BOOTSTRAP' if len(kept) < minimum_valid else
                            'IMPROVEMENT_SUPPORTED' if interval[0] > 0 else
                            'DEGRADATION_SUPPORTED' if interval[1] < 0 else 'INSUFFICIENT_EVIDENCE')
    summary = {'status': 'COMPLETE' if len(kept) >= minimum_valid else 'UNSTABLE_BOOTSTRAP',
        'rows': len(truth), 'arms': point, 'comparisons': comparisons, 'formal_decisions': formal,
        'bootstrap': {'draws': draws, 'seed': seed, 'valid_draws': int(valid.sum()), 'minimum_valid': minimum_valid,
                      'method': 'Paired sequence bootstrap; percentile intervals; common joint finite mask.'},
        'formal_comparisons': ['B-A', 'C-B'], 'formal_interval_level': .975,
        'interpretation': 'Fixed three-context external comparison; not a multi-seed release claim.'}
    return summary, samples


def descriptive(values, better_positive=True):
    values = np.asarray(values, float)
    return {'mean': float(values.mean()), 'median': float(np.median(values)),
            'q10': float(np.quantile(values, .1)), 'q90': float(np.quantile(values, .9)),
            'better': int(np.sum(values > 0 if better_positive else values < 0)),
            'ties': int(np.sum(values == 0)),
            'worse': int(np.sum(values < 0 if better_positive else values > 0))}


def internal_summary(records):
    seeds = sorted({int(row['seed']) for row in records})
    lookup = {(int(row['seed']), row['arm']): row for row in records}
    assert len(lookup) == len(records) == 3*len(seeds)
    arms = {name: {metric: descriptive([lookup[seed, name][metric] for seed in seeds]) for metric in METRICS} for name in ARMS}
    for values in arms.values():
        for summary in values.values():
            for key in ('better', 'ties', 'worse'):
                del summary[key]
    contrasts = {contrast: {metric: descriptive([lookup[seed, new][metric] - lookup[seed, old][metric] for seed in seeds], metric == 'spearman')
                             for metric in METRICS} for contrast, (new, old) in CONTRASTS.items()}
    return {'seeds': len(seeds), 'arms': arms, 'comparisons': contrasts,
            'inference': 'Descriptive results across overlapping splits. No independent-split confidence interval or effective sample count inflation.',
            'new_training_rows_per_split': 720, 'validation_rows_per_split': 180}


def summarize(out, cfg):
    from .returns import rows, read, write, csv_write
    plan = read(cfg / 'frozen_plan.json')
    records = []
    for split in read(cfg / 'shared_splits.json'):
        folder = out / 'internal' / str(split['seed'])
        actual = rows(folder / 'validation_truth.csv')
        y = [float(row['gbsa']) for row in actual]
        for arm in ARMS:
            p = rows(folder / arm / 'predictions.csv')
            assert [row['candidate_id'] for row in p] == [row['candidate_id'] for row in actual]
            records.append({'seed': split['seed'], 'arm': arm, **metrics(y, [float(row['pred_gbsa']) for row in p])})
    csv_write(out / 'internal_metrics.csv', records, ['seed', 'arm', *METRICS])
    write(out / 'internal_summary.json', internal_summary(records))
    released = rows(out / 'R100_revealed.csv')
    valid = [row for row in released if row['measurement_status'] == 'pass' and row['QC'] == 'pass']
    by_id = {row['candidate_id']: row for row in valid}
    ids = [row['candidate_id'] for row in valid]
    predictions = {}
    for arm in ARMS:
        prediction = rows(out / 'final' / arm / 'predictions.csv')
        p = {row['candidate_id']: row for row in prediction}
        assert set(p) == {row['candidate_id'] for row in released}
        assert all(p[cid]['sequence'] == by_id[cid]['sequence'] for cid in ids)
        predictions[arm] = [float(p[cid]['pred_gbsa']) for cid in ids]
    settings = plan['final']
    result, samples = external_summary([float(by_id[cid]['gbsa']) for cid in ids], predictions,
          settings['bootstrap_draws'], settings['bootstrap_seed'], settings['minimum_valid_bootstrap'])
    result['returned_R_rows'] = len(released)
    result['failed_R_rows'] = len(released)-len(valid)
    result['candidate_ids'] = ids
    write(out / 'R_summary.json', result)
    np.savez_compressed(out / 'R_bootstrap_samples.npz', metrics=samples, arms=np.asarray(ARMS), metric_names=np.asarray(METRICS))
    return {'status': 'EVALUATED_FROZEN_THREE_ARM_COMPARISON', 'internal_seeds': len(records)//3,
            'R_valid_rows': len(valid), 'formal_decisions': result['formal_decisions'], 'model_calls_added': 0}


def cpu_tests():
    y = np.arange(8, dtype=float)
    assert metrics(y, y)['spearman'] > .999999999 and metrics(y, y)['rmse'] == 0
    predictions = {'A': y[::-1], 'B': y, 'C': y.copy()}
    summary, samples = external_summary(y, predictions, draws=100, minimum_valid=95)
    assert summary['formal_decisions']['B-A'] == 'IMPROVEMENT_SUPPORTED'
    assert summary['comparisons']['C-B']['spearman']['mean'] == 0
    assert summary['comparisons']['C-B']['spearman']['CI95'] == [0., 0.]
    assert np.array_equal(samples, paired_bootstrap(y, predictions, draws=100), equal_nan=True)
    test_records = [{'seed': seed, 'arm': arm, **metrics(y, predictions[arm])} for seed in (1, 2) for arm in ARMS]
    result = internal_summary(test_records)
    assert result['comparisons']['B-A']['spearman']['better'] == 2
    assert 'CI95' not in result['comparisons']['B-A']['spearman']
    return {'status': 'PASS', 'checks': 7, 'fixture_only': True, 'model_calls_added': 0}
