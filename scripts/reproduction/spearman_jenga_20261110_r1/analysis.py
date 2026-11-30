"""Independent saved-array verification and paired scientific decisions."""
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .protocol import ARMS, CANDIDATES, OUT, TASKS, load_data, read, write
from scripts.reproduction.spearman_gain_20261109_r1.protocol import paired


METRICS = ('spearman','top10_recall','best10_regret','MAE','RMSE')
MECHANISMS = (('K_JENGA','K_SITE'),('K_SITE','P_B'))


def audit_model_arrays(folder,arm,train_codes,train_y,query_codes,prediction,steps,query_folder=None):
    """Reconstruct saved means with NumPy, without any fitted-model API."""
    q = query_folder or folder
    if arm=='P_B':
        with np.load(q/'native/prediction.npz') as native:
            assert native['view_means'].shape==(8,len(prediction))
            assert np.array_equal(native['prediction'],prediction)
            assert np.allclose(native['view_means'].mean(0),prediction,atol=1e-5,rtol=1e-5)
            assert np.allclose(native['mean_bucket_probabilities']@native['bucket_means'],
                               prediction,atol=1e-5,rtol=1e-5)
        actual=read(q/'native/forward_precision_actual.json')
        assert actual['views']==8 and actual['training_state_isolated']
        assert actual['GPU_training_prefix_and_statistics_valid']
        assert actual['parameter_dtypes']==['torch.float32']
        for row in actual['observations']:
            assert not row['autocast_enabled'] and not row['grad_enabled']
            assert all(d=='torch.float32' for d in row['float_input_dtypes'])
        weight=read(folder/'weight_no_update.json')
        assert weight['sampled_parameter_values_unchanged'] and weight['gradients_all_none']
        with np.load(folder/'validated_training_y.npz') as saved:
            assert np.array_equal(saved['y'],train_y.astype(saved['y'].dtype))
    else:
        k=read(folder/'kernel.json')
        assert len(k['step_nll'])==steps and np.isfinite(k['step_nll']).all()
        assert np.isclose(k['target_mean'],train_y.mean(),atol=1e-12,rtol=1e-12)
        assert np.isclose(k['target_scale'],train_y.std(),atol=1e-12,rtol=1e-12)
        with np.load(folder/'fitted_arrays.npz') as state:
            assert np.array_equal(state['train_codes'],train_codes) and np.array_equal(state['train_y'],train_y)
            assert state['site_factors'].shape==(12,4,4) and state['alpha'].shape==(len(train_y),1)
            theta=state['theta']
            if arm=='K_SITE':
                rho=np.exp(theta)
                expected=np.repeat(((1-rho)/(1+3*rho))[:,None,None],16,axis=1).reshape(12,4,4)
            else:
                pi=np.exp(theta[:,1:]-theta[:,1:].max(1,keepdims=True))
                pi/=pi.sum(1,keepdims=True)
                rho=np.exp(theta[:,0])
                denom=1+(1-pi)/pi*rho[:,None]
                expected=(1-rho[:,None,None])/np.sqrt(denom[:,:,None]*denom[:,None,:])
            for factor in expected:
                np.fill_diagonal(factor,1.)
            assert np.allclose(state['site_factors'],expected,rtol=1e-12,atol=1e-12)
            rebuilt=[]
            for rows in np.array_split(query_codes,max(1,math.ceil(len(query_codes)/32))):
                cross=np.full((len(rows),len(train_codes)),float(state['variance']))
                for site in range(12):
                    cross*=expected[site,rows[:,site,None],train_codes[None,:,site]]
                rebuilt.extend((cross@state['alpha']).ravel()*float(state['target_scale'])+float(state['target_mean']))
            assert np.allclose(rebuilt,prediction,rtol=1e-9,atol=1e-10),'Saved kernel mean reconstruction'
        assert read(q/'state_differences.json')['training_state_isolated']


def review_synthetic(plan):
    start=__import__('time').perf_counter()
    with np.load(OUT/'synthetic_inputs.npz') as fixture:
        codes,y,ids=fixture['codes'],fixture['truth'],fixture['ids']
    from .worker import synthetic_data
    expected,truth,identity,spec,queries=synthetic_data(plan)
    assert np.array_equal(codes,expected) and np.array_equal(y,truth) and np.array_equal(ids,identity)
    train=np.asarray(spec['train'])
    for arm in ARMS:
        folder=OUT/'units/preflight/synthetic'/str(plan['synthetic_seed'])/arm
        assert read(folder/'acceptance.json')['status']=='PASS'
        for name,rows in queries.items():
            q=folder/name
            with np.load(q/'predictions.npz') as saved:
                assert np.array_equal(train,saved['train']) and np.array_equal(rows,saved['test'])
                assert np.array_equal(saved['truth'],y[rows]) and np.array_equal(saved['test_ids'],ids[rows])
                pred=saved['prediction']
            audit_model_arrays(folder,arm,codes[train],y[train],codes[rows],pred,
                               plan['synthetic_kernel_steps'],query_folder=q)
    write(OUT/'synthetic_saved_array_audit.json',dict(status='PASS',queries=15,
          additional_fits=0,additional_predictions=0,wall_seconds=__import__('time').perf_counter()-start))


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
    keys = ('train','test','seed','task','model_seed')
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
            audit_model_arrays(folder,arm,codes[tr],truths[tr],codes[te],prediction,plan['kernel_steps'])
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
        index_basis='global_D0_then_sorted_N',R_truth_read=False,
        checks=['exact_partition','ID_truth_alignment','five_metrics','training_scaling',
                'saved_mean_reconstruction','training_state_isolation','parameter_schema']))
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
                tail = .025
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
    trainable = {'K_JENGA':62}
    eligible = sorted((a for a in gates if gates[a]['eligible']),
                      key=lambda a:(-gates[a]['old_gain'],times[a],trainable[a],a))
    result = dict(phase=phase,gates=gates,selected=eligible[0] if eligible else None,
                  saved_array_audit='PASS',units=len(rows))
    write(OUT/f'{phase}_decision.json',result)
    return result
