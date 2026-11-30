"""Independent saved-array verification and paired scientific decisions."""
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .protocol import ARMS, CANDIDATES, OUT, TASKS, load_data, read, write
from scripts.reproduction.spearman_gain_20261109_r1.protocol import paired


METRICS = ('spearman','top10_recall','best10_regret','MAE','RMSE')
MECHANISMS = (('K_SITE','K_SHARED'),('S_TUNE','S_FROZEN'),
              ('S_RANK','S_TUNE'),('S_TUNE','S_RANDOM'))


def independent_metrics(y,p,ids):
    r,s = rankdata(y),rankdata(p)
    r -= r.mean()
    s -= s.mean()
    n = math.ceil(len(y)*.1)
    actual = sorted(range(len(y)),key=lambda i:(y[i],ids[i]))
    pred = sorted(range(len(y)),key=lambda i:(p[i],ids[i]))
    return dict(spearman=float(np.dot(r,s)/(np.linalg.norm(r)*np.linalg.norm(s))),
                top10_recall=len(set(actual[:n]) & set(pred[:n]))/n,
                best10_regret=float(min(y[pred[:10]])-min(y)),
                MAE=float(np.mean(abs(y-p))),RMSE=float(np.sqrt(np.dot(y-p,y-p)/len(y))))


def weighted_ranks(x,weights):
    order = np.argsort(x,kind='stable')
    xs = x[order]
    starts = np.r_[0,1+np.flatnonzero(xs[1:]!=xs[:-1])]
    sums = np.add.reduceat(weights[:,order],starts,axis=1)
    mid = np.cumsum(sums,axis=1)-.5*sums
    expanded = np.repeat(mid,np.diff(np.r_[starts,len(xs)]),axis=1)
    ranks = np.empty_like(expanded)
    ranks[:,order] = expanded
    return ranks


def weighted_sp(ranks, x, weights):
    p = weighted_ranks(x,weights)
    n = weights.sum(axis=1,keepdims=True)
    r = ranks-(ranks*weights).sum(axis=1,keepdims=True)/np.maximum(n,1)
    p -= (p*weights).sum(axis=1,keepdims=True)/np.maximum(n,1)
    denom = np.sqrt((weights*r*r).sum(axis=1)*(weights*p*p).sum(axis=1))
    return np.divide((weights*r*p).sum(axis=1),denom,out=np.full(len(denom),np.nan),where=denom>0)


def cluster_intervals(store, frame, specs, comparisons, plan):
    records = []
    for i,task in enumerate(TASKS):
        task_specs = [spec for spec in specs if spec['task']==task]
        unique_rows = np.unique(np.concatenate([spec['test'] for spec in task_specs]))
        values = frame.A.to_numpy() if task=='A_GROUP' else frame.candidate_id.to_numpy()
        labels = np.unique(values[unique_rows])
        rng = np.random.default_rng(plan['bootstrap_seed']+30+i)
        counts = rng.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=plan['cluster_draws'])
        deltas = {(a,b):[] for a,b in comparisons}
        for spec in task_specs:
            y = frame.gbsa.to_numpy()[spec['test']]
            weights = counts[:,np.searchsorted(labels,values[spec['test']])].astype(np.float64)
            ranks = weighted_ranks(y,weights)
            scores = {arm:weighted_sp(ranks,store[(task,spec['seed'],arm)],weights)
                      for arm in {arm for pair in comparisons for arm in pair}}
            for a,b in comparisons:
                deltas[(a,b)].append(scores[a]-scores[b])
        for (a,b),difference in deltas.items():
            means = np.mean(difference,axis=0)
            finite = means[np.isfinite(means)]
            ci = np.quantile(finite,[.025,.975]).tolist() if finite.size else [None,None]
            records.append(dict(task=task,arm=a,baseline=b,unit='A_fragment' if task=='A_GROUP' else 'sequence',
                                valid_draws=len(finite),low=ci[0],high=ci[1]))
    return records


def review(specs, arms, phase, plan, compare=True):
    frame,codes = load_data()
    truths, ids = frame.gbsa.to_numpy(), frame.candidate_id.to_numpy(dtype=str)
    keys = ('train','test','F','V','seed','task')
    rows, strata, saved, costs = [], [], {}, []
    for spec in specs:
        task,seed = spec['task'],spec['seed']
        tr,te = np.asarray(spec['train']),np.asarray(spec['test'])
        assert not set(tr)&set(te)
        distance = np.concatenate([(codes[chunk,None]!=codes[None,tr]).sum(2).min(1)
                                   for chunk in np.array_split(te,math.ceil(len(te)/32))])
        A = frame.A.isin(frame.A.iloc[tr]).to_numpy()[te]
        B = frame.B.isin(frame.B.iloc[tr]).to_numpy()[te]
        for arm in arms:
            folder = OUT/'units'/phase/task/str(seed)/arm
            record = read(folder/'complete.json')
            assert all(record[key]==spec[key] for key in keys) and record['arm']==arm
            with np.load(folder/'predictions.npz') as archive:
                assert np.array_equal(tr,archive['train']) and np.array_equal(te,archive['test'])
                assert np.array_equal(ids[te],archive['test_ids']) and np.array_equal(truths[te],archive['truth'])
                prediction = archive['prediction']
            assert np.isfinite(prediction).all()
            result = independent_metrics(truths[te],prediction,ids[te])
            assert all(np.isclose(result[k],record['metrics'][k],rtol=1e-12,atol=1e-12) for k in METRICS)
            if arm=='P_B':
                with np.load(folder/'native'/'prediction.npz') as native:
                    views = native['view_means']
                    assert views.shape==(8,len(te)) and np.isfinite(views).all()
            elif arm.startswith('K_'):
                k = read(folder/'kernel.json')
                assert len(k['step_nll'])==plan['kernel_steps']
                assert np.isclose(k['target_mean'],truths[tr].mean()) and np.isclose(k['target_scale'],truths[tr].std())
            else:
                stages = read(folder/'training.json')
                f,v = np.asarray(spec['F']),np.asarray(spec['V'])
                with np.load(folder/'validation.npz') as validation:
                    rows_in_cache = validation['rows']
                    if phase=='repeat':
                        # A cold repeat encodes just its train and test rows, in sorted order.
                        cache_rows = np.union1d(tr,te)
                        assert np.issubdtype(rows_in_cache.dtype,np.integer)
                        assert np.all((0<=rows_in_cache) & (rows_in_cache<len(cache_rows)))
                        validation_rows = cache_rows[rows_in_cache]
                    else:
                        validation_rows = rows_in_cache
                    assert np.array_equal(validation_rows,v) and np.array_equal(validation['truth'],truths[v])
                    scores = [independent_metrics(truths[v],p,ids[v])['spearman'] for p in validation['scores']]
                expected = [epoch['validation_sp'] for epoch in stages[0]['history']]
                assert np.allclose(scores,expected,atol=1e-12)
                assert len(stages[1]['history'])==int(np.argmax(expected))+1
                for stage,part in zip(stages,(f,tr)):
                    assert np.isclose(stage['target_mean'],truths[part].mean())
                    assert np.isclose(stage['target_scale'],truths[part].std())
            rows.append(dict(task=task,seed=seed,arm=arm,**result))
            saved[(task,seed,arm)] = prediction
            cost = record['cost']
            costs.append(dict(task=task,seed=seed,arm=arm,unit_wall_seconds=cost['wall_seconds'],
                              CPU_seconds=cost['cpu_seconds'],peak_reserved_bytes=cost['peak_reserved_bytes'],
                              fit_wall_seconds=cost['fit']['wall_seconds'],fit_CUDA_seconds=cost['fit']['CUDA_seconds']))
            for field, bins in [('distance',np.minimum(distance,4)),('AB_seen',A.astype(int)*2+B)]:
                for value in np.unique(bins):
                    mask = bins==value
                    result = independent_metrics(truths[te][mask],prediction[mask],ids[te][mask]) if mask.sum()>2 and (
                        np.ptp(truths[te][mask])>0 and np.ptp(prediction[mask])>0) else {'spearman':None}
                    strata.append(dict(task=task,seed=seed,arm=arm,field=field,bin=int(value),
                                       rows=int(mask.sum()),**result))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/f'{phase}_metrics.csv',index=False)
    pd.DataFrame(strata).to_csv(OUT/f'{phase}_strata.csv',index=False)
    pd.DataFrame(costs).to_csv(OUT/f'{phase}_costs.csv',index=False)
    write(OUT/f'{phase}_audit.json',dict(status='PASS',units=len(rows),additional_model_calls=0,
        validation_index_basis='sorted_train_test_union' if phase=='repeat' else 'global_data_rows'))
    if not compare:
        return metrics
    candidates = [arm for arm in arms if arm in CANDIDATES]
    main = [(arm,'P_B') for arm in candidates]
    comparisons = main + [p for p in MECHANISMS if all(a in arms for a in p)]
    outcomes = []
    gates = {}
    table = metrics.set_index(['task','seed','arm'])
    for arm,baseline in comparisons:
        by_task = {}
        for i,task in enumerate(TASKS):
            seeds = [spec['seed'] for spec in specs if spec['task']==task]
            index = np.random.default_rng(plan['bootstrap_seed']+i).integers(0,len(seeds),
                         size=(plan['bootstrap_draws'],len(seeds)))
            by_task[task] = {}
            for metric in METRICS:
                a = table.loc[[(task,seed,arm) for seed in seeds],metric].to_numpy()
                b = table.loc[[(task,seed,baseline) for seed in seeds],metric].to_numpy()
                tail = .00625 if phase=='development' and task=='OLD' and metric=='spearman' and (arm,baseline) in main else .025
                result = paired(a,b,index,tail)
                positive = np.sort(np.maximum(a-b,0))
                result['largest_three_positive_share'] = float(positive[-3:].sum()/positive.sum()) if positive.sum() else None
                outcomes.append(dict(arm=arm,baseline=baseline,task=task,metric=metric,**result))
                by_task[task][metric] = result
        if (arm,baseline) in main:
            old = by_task['OLD']['spearman']
            checks = dict(old_mean=old['mean']>=plan['min_old_delta'],old_ci=old['low']>0,
                          old_wins=old['wins']/old['n']>=plan['old_win_fraction'])
            for task in TASKS:
                m = by_task[task]
                if task!='OLD':
                    checks[task+'_sp'] = m['spearman']['low']>=plan['protection_sp']
                checks[task+'_recall'] = m['top10_recall']['mean']>=plan['protection_recall']
                checks[task+'_regret'] = m['best10_regret']['mean']<=plan['protection_regret']
            gates[arm] = dict(eligible=all(checks.values()),checks=checks,old_gain=old['mean'])
    pd.DataFrame(outcomes).to_csv(OUT/f'{phase}_paired.csv',index=False)
    write(OUT/f'{phase}_cluster_intervals.json',cluster_intervals(saved,frame,specs,main,plan))
    times = pd.DataFrame(costs).groupby('arm').unit_wall_seconds.median()
    trainable = {'K_SITE':14,'S_FROZEN':101825,'S_TUNE':14277601,'S_RANK':14277601}
    eligible = sorted((a for a in gates if gates[a]['eligible']),
                      key=lambda a:(-gates[a]['old_gain'],times[a],trainable[a],a))
    result = dict(phase=phase,gates=gates,selected=eligible[0] if eligible else None,
                  saved_array_audit='PASS',units=len(rows))
    write(OUT/f'{phase}_decision.json',result)
    return result
