"""One development choice and the predeclared confirmation intersection gate."""
import numpy as np
from .common import derived

def paired_interval(values,seed):
    values=np.asarray(values,dtype=np.float64);assert np.isfinite(values).all()
    rng=np.random.default_rng(seed)
    samples=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    positive=np.sort(values[values>0])[::-1]
    return {'mean':float(values.mean()),'median':float(np.median(values)),'CI_low':float(lo),'CI_high':float(hi),
            'wins':int((values>1e-12).sum()),'ties':int((abs(values)<=1e-12).sum()),'losses':int((values < -1e-12).sum()),
            'largest10_positive_share':None if positive.sum()==0 else float(positive[:10].sum()/positive.sum())}

def development_choice(records):
    entries={}
    for phase in ['random','group']:
        subset=[r for r in records if r['phase']==phase and r['initial_size']==400]
        entries[phase]={(r['seed'],r['method']):r['spearman'] for r in subset}
    eligible=[];detail={}
    for method in ['D','G','V','E']:
        means={}
        for phase in entries:
            seeds=sorted({k[0] for k in entries[phase]})
            assert len(seeds)==30
            means[phase]=float(np.mean([entries[phase][s,method]-entries[phase][s,'R'] for s in seeds]))
        detail[method]=means
        detail[method]['group_post_spearman_mean']=float(np.mean([entries['group'][s,method] for s in sorted({k[0] for k in entries['group']})]))
        if means['group']>0 and means['random']>=-.01:eligible.append(method)
    chosen=max(eligible,key=lambda k:(detail[k]['group_post_spearman_mean'],-['D','G','V','E'].index(k))) if eligible else None
    return {'selected_S':chosen,'comparisons_to_R':detail,'candidate_set':eligible,'confirmation_methods':list(dict.fromkeys([chosen,'R','G'])) if chosen else ['R','G']}

def confirmation_choice(records,selected):
    output={};primary=None;noninferiority=None
    comparison_method=selected or 'G'
    if comparison_method:
        for phase in ['random','group']:
            for size in [200,400,800]:
                part=[r for r in records if r['phase']==phase and r['initial_size']==size]
                lookup={(r['seed'],r['method']):r for r in part};seeds=sorted({r['seed'] for r in part});assert len(seeds)==100
                for baseline in ['R','G']:
                    for metric in ['spearman','mae','rmse']:
                        differences=[lookup[s,comparison_method][metric]-lookup[s,baseline][metric] for s in seeds]
                        result=paired_interval(differences,derived(size,21 if phase=='group' else 22))
                        output[f'{phase}_L{size}_{comparison_method}_minus_{baseline}_{metric}']=result
                        if selected and size==400 and baseline=='R' and metric=='spearman':
                            if phase=='group':primary=result
                            else:noninferiority=result
        passed=bool(selected) and primary['mean']>0 and primary['CI_low']>0 and noninferiority['CI_low']>=-.01
    else:passed=False
    return {'selected_S':selected,'confirmation_passed':bool(passed),'adopted_method':selected if passed else 'R',
            'primary_group_L400':primary,'random_L400_noninferiority':noninferiority,'paired_comparisons':output,
            'fallback':'Q_uniform_random_900' if not passed else None}
