"""Paired predictive endpoints and the registered recommendation gate."""
import numpy as np
from scipy.stats import rankdata, pearsonr


def metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    assert np.isfinite(truth).all() and np.isfinite(prediction).all()
    assert np.ptp(truth) > 0 and np.ptp(prediction) > 0
    return {'spearman': float(pearsonr(rankdata(truth), rankdata(prediction)).statistic),
            'mae': float(np.mean(abs(truth-prediction))), 'rmse': float(np.sqrt(np.mean((truth-prediction)**2)))}


def interval(values, seed):
    values = np.asarray(values, dtype=float)
    samples = values[np.random.default_rng(seed).integers(0, len(values), (10000, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'median': float(np.median(values)), 'CI95': np.quantile(samples, [.025, .975]).tolist(),
            'wins': int((values > 1e-12).sum()), 'ties': int((abs(values) <= 1e-12).sum()), 'losses': int((values < -1e-12).sum())}


def summarize(records):
    result = {}
    for phase, seed in [('group', 2026110301), ('random', 2026110302)]:
        lookup = {(r['seed'], r['method']): r for r in records if r['phase'] == phase}
        seeds = sorted({key[0] for key in lookup})
        assert len(seeds) == 100
        phase_result = {'seeds': 100, 'means': {m: {metric: float(np.mean([lookup[s, m][metric] for s in seeds])) for metric in ['spearman', 'mae', 'rmse', 'learning_increment']} for m in ['initial', 'v2_R', 'VNS', 'greedy']}}
        for other in ['v2_R', 'greedy']:
            for metric in ['spearman', 'mae', 'rmse']:
                phase_result['VNS_minus_'+other+'_'+metric] = interval([lookup[s, 'VNS'][metric]-lookup[s, other][metric] for s in seeds], seed)
        result[phase] = phase_result
    primary = result['group']['VNS_minus_v2_R_spearman']
    secondary = result['random']['VNS_minus_v2_R_spearman']
    passed = primary['mean'] > 0 and primary['CI95'][0] > 0 and secondary['CI95'][0] >= -.01
    return {'status': 'COMPLETE_PAIRED_PREDICTIVE_REPLAY', 'phases': result, 'VNS_passed_registered_gate': passed,
            'recommendation': 'VNS_experimental_batch' if passed else 'preserve_v2_uniform_batch',
            'mechanism_transfer_limit': 'no complete measured N1 neighborhood in the 2004-row dataset; finite-pool adapter does not validate full 396-sequence mechanism allocation',
            'new_candidate_space_gain_quantified': False}
