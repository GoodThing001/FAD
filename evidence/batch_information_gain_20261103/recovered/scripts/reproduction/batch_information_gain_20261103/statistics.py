"""Predeclared development choice and single-winner confirmation endpoints."""
import numpy as np
from scipy.stats import rankdata, pearsonr
from .common import derived


def metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    assert np.isfinite(truth).all() and np.isfinite(prediction).all() and np.ptp(prediction)>0
    return {'spearman': float(pearsonr(rankdata(truth), rankdata(prediction)).statistic),
            'mae': float(np.mean(abs(truth-prediction))), 'rmse': float(np.sqrt(np.mean((truth-prediction)**2)))}


def interval(values, seed, higher_better=True):
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (10000, len(values)))
    ci = np.quantile(values[draws].mean(1), [.025, .975])
    oriented = values if higher_better else -values
    return {'mean': float(values.mean()), 'median': float(np.median(values)), 'CI95': ci.tolist(),
            'better': int((oriented > 1e-12).sum()), 'ties': int((abs(oriented)<=1e-12).sum()),
            'worse': int((oriented < -1e-12).sum()), 'better_direction': 'higher' if higher_better else 'lower'}


def summarize(records, stage):
    output = {}
    for phase, stream in [('group', 10), ('random', 20)]:
        part = [r for r in records if r['stage']==stage and r['phase']==phase]
        lookup = {(r['seed'], r['method']): r for r in part}
        seeds = sorted({r['seed'] for r in part}); methods = sorted({r['method'] for r in part})
        assert len(seeds)==(30 if stage=='development' else 100)
        result = {'seeds': len(seeds), 'means': {m: {key: float(np.mean([lookup[s,m][key] for s in seeds]))
                  for key in ['spearman','mae','rmse','learning_increment']} for m in methods}, 'comparisons': {}}
        for method in [m for m in methods if m not in ['initial','v2_R']]:
            comparison = {}
            for metric in ['spearman','mae','rmse']:
                values = [lookup[s,method][metric]-lookup[s,'v2_R'][metric] for s in seeds]
                comparison[metric] = interval(values, derived(20261103, stream), metric=='spearman')
                if metric!='spearman':
                    comparison[metric+'_relative'] = interval([v/lookup[s,'v2_R'][metric] for s,v in zip(seeds,values)],derived(20261103,stream),False)
            result['comparisons'][method] = comparison
        output[phase] = result
    return output


def development(records):
    summary = summarize(records, 'development')
    eligible = [m for m in ['IVR','LCMD'] if summary['group']['comparisons'][m]['spearman']['mean']>0
                and summary['random']['comparisons'][m]['spearman']['mean']>=-.005]
    winner = max(eligible, key=lambda m: summary['group']['comparisons'][m]['spearman']['mean']) if eligible else None
    return {'stage':'development','phases':summary,'winner':winner,'confirmation_authorized_by_gate':winner is not None}


def confirmation(records, winner):
    summary = summarize(records, 'confirmation')
    group = summary['group']['comparisons'][winner]['spearman']
    rand = summary['random']['comparisons'][winner]['spearman']
    gates = {'group_mean_at_least_0_005': group['mean']>=.005, 'group_CI_lower_positive': group['CI95'][0]>0,
             'random_CI_lower_at_least_minus_0_005':rand['CI95'][0]>=-.005,
             'error_noninferiority':all(summary[p]['comparisons'][winner][m+'_relative']['CI95'][1]<=.01
                                       for p in ['group','random'] for m in ['mae','rmse'])}
    return {'stage':'confirmation','phases':summary,'winner':winner,'gates':gates,'promote':all(gates.values()),
            'recommendation':winner if all(gates.values()) else 'preserve_v2', 'true_new_space_gain_quantified':False}
