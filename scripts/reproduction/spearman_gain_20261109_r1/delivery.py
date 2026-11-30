"""Read back saved predictions and produce the scientific decision and report."""
from collections import Counter
from pathlib import Path
import time

import numpy as np
from scipy.stats import rankdata

from .protocol import CFG, OUT, ROOT, TAG, TASKS, CANDIDATES, read, rows, table, write


def rho(truth, pred):
    if len(truth)<2 or np.ptp(truth)==0 or np.ptp(pred)==0:
        return None
    a,b=rankdata(truth),rankdata(pred)
    a-=a.mean()
    b-=b.mean()
    return float(np.dot(a,b)/np.sqrt(np.dot(a,a)*np.dot(b,b)))


def expected_unit(spec,splits):
    phase,task,seed,arm=(spec[k] for k in ('phase','task','split_seed','arm'))
    if phase=='bridge':
        item=next(s for s in splits[phase] if s['seed']==seed)
    elif phase=='final':
        item=splits['final']
    else:
        item=next(s for s in splits[phase][task] if s['seed']==seed)
    d=item['D0']
    te=item.get('test',[])
    model_seed=seed
    if arm.startswith('SUP_T_'):
        _,number=arm.rsplit('_',1)
        fold=item['inner'][int(number)]
        d,te,model_seed=fold['train'],fold['test'],fold['seed']
        assert spec['recipe']==arm[4:-2]
    else:
        assert spec['recipe']==('T_B' if arm in ('SUP','F_B') else arm)
    train=list(d)
    if arm not in ('H0','HS','T_OLD') and spec['recipe'] not in ('H0','HS','T_OLD'):
        train+=item['N']
    if arm=='SUP' or spec['recipe'] in ('HS','HNS','T_C'):
        train+=item['S']
    assert spec['train']==train and spec['test']==te and spec['model_seed']==model_seed
    return item


def close(a,b,tol=1e-12):
    return (a is None and b is None) or (
        a is not None and b is not None and abs(float(a)-float(b))<=tol)


def check_phase(c,phase):
    """Use recorded truth/predictions and a separate rank-correlation calculation."""
    started=time.perf_counter()
    from .worker import unit_folder
    identifiers=rows(CFG/'row_identity.csv')
    sources=np.asarray([r['source'] for r in identifiers])
    r_ids={r['candidate_id'] for r in rows(ROOT/c.plan['inputs']['R'])}
    r_sequences={r['Sequence'] for r in rows(ROOT/c.plan['inputs']['R'])}
    assert not set(c.ids)&r_ids and not {r['Sequence'] for r in identifiers}&r_sequences
    result={}
    counters=Counter()
    for path in sorted((OUT/'units'/phase).glob('*/*/*/complete.json')):
        record=read(path)
        spec=record['spec']
        if phase=='preflight':
            with np.load(path.parent/'predictions.npz') as array:
                assert array['raw_views'].shape==(8,len(spec['test']))
                assert np.allclose(array['raw_views'].mean(0),array['prediction'],atol=1e-5,rtol=1e-5)
            counters['technical_predictions']+=1
            continue
        item=expected_unit(spec,c.splits)
        tr=np.asarray(spec['train'])
        te=np.asarray(spec['test'],dtype=int)
        assert not set(tr)&set(te)
        assert not set(sources[tr])&{'R'}
        if spec['task']=='A_GROUP':
            assert not set(c.groups[tr])&set(item['test_A'])
            if not spec['arm'].startswith('SUP_T_'):
                assert set(c.groups[te])==set(item['test_A'])
        if spec['arm'].startswith('SUP_T_'):
            assert not set(tr)&set(item['test'])
            assert set(sources[te])=={'D0'}
        if not len(te):
            counters['final_contexts']+=1
            continue
        with np.load(path.parent/'predictions.npz') as array:
            assert array['train'].tolist()==spec['train'] and array['test'].tolist()==spec['test']
            assert np.array_equal(array['test_ids'],c.ids[te])
            assert np.array_equal(array['truth'],c.y[te])
            y,p=array['truth'],array['prediction']
            assert np.isfinite(p).all() and p.shape==y.shape
            value=rho(y,p)
            assert close(value,record['metrics']['spearman'])
            assert close(float(np.mean(np.abs(y-p))),record['metrics']['MAE'])
            assert close(float(np.sqrt(np.mean((y-p)**2))),record['metrics']['RMSE'])
            if record['views']==8:
                assert array['raw_views'].shape==(8,len(te))
                atol=1e-5 if spec['recipe']=='P_B' else 1e-6
                assert np.allclose(array['raw_views'].mean(0),p,atol=atol,rtol=atol)
                counters['model_predictions']+=1
            else:
                assert spec['arm'] in ('F_B','SUP')
                a,b=record['components']
                with np.load(unit_folder(a)/'predictions.npz') as aa, np.load(unit_folder(b)/'predictions.npz') as bb:
                    assert np.array_equal(aa['test_ids'],array['test_ids'])
                    assert np.array_equal(bb['test_ids'],array['test_ids'])
                    alpha=record['alpha']
                    assert np.array_equal((1-alpha)*aa['prediction'].astype(float)+alpha*bb['prediction'].astype(float),p)
                if spec['arm']=='F_B':
                    assert alpha==.5 and [a['arm'],b['arm']]==['T_B','P_B']
                else:
                    inner=record['inner_selection']
                    assert [a['arm'],b['arm']]==['T_B','T_C']
                    grid=np.array([0.,.25,.5,1.])
                    score=[]
                    for left,right in zip(inner['fold_units'][::2],inner['fold_units'][1::2]):
                        expected_unit(left,c.splits)
                        expected_unit(right,c.splits)
                        assert left['test']==right['test'] and left['model_seed']==right['model_seed']
                        with np.load(unit_folder(left)/'predictions.npz') as aa, np.load(unit_folder(right)/'predictions.npz') as bb:
                            assert np.array_equal(aa['truth'],bb['truth'])
                            score.append([rho(aa['truth'],(1-w)*aa['prediction'].astype(float)+w*bb['prediction'].astype(float)) for w in grid])
                    means=np.asarray(score).mean(axis=0)
                    assert np.allclose(np.asarray(score).T,inner['fold_spearman'],atol=1e-12,rtol=0)
                    assert alpha==grid[np.where(means>=means.max()-1e-12)[0][0]]
                    counters['SUP_alpha_choices']+=1
                counters['array_fusions']+=1
        key=(spec['task'],spec['split_seed'],spec['arm'])
        assert key not in result
        result[key]=value
    for r in c.metrics_by_phase.get(phase,[]):
        key=(r['task'],r['seed'],r['arm'])
        if r['status']=='COMPLETE':
            assert key in result and close(result[key],r['spearman'])
        else:
            assert key not in result
    write(OUT/f'independent_{phase}_review.json',dict(status='PASS_SAVED_RECORDS_REVIEW',
          phase=phase,records=dict(counters),wall_seconds=time.perf_counter()-started,
          new_model_calls=0,R_truth_read=False))
    return result


def audit_decision(c,phase,science):
    """Check the complete comparison family and the conjunctive confirmation gate."""
    phase_path=OUT/f'independent_{phase}_review.json'
    data=check_phase(c,phase)
    if science['status']=='NOT_COMPLETE':
        return
    n=30 if phase=='development' else 100
    seed=2026110999 if phase=='development' else 2026111000
    index=np.random.Generator(np.random.PCG64(seed)).integers(0,n,(20000,n))
    probability=.05/18 if phase=='development' else .025
    candidates=CANDIDATES if phase=='development' else (science['winner'],)
    comps={}
    def compare(task,arm,base):
        seeds=[s['seed'] for s in c.splits[phase][task]]
        delta=np.asarray([data[task,s,arm]-data[task,s,base] for s in seeds])
        low,high=np.quantile(np.take(delta,index).sum(axis=1)/n,[probability,1-probability])
        return float(delta.sum()/n),float(low),float(high)
    for t in TASKS:
        for a in candidates:
            comps[t,a]=compare(t,a,'T_B')
    if phase=='development':
        eligible=[]
        table_rows=rows(OUT/'paired_results.csv')
        for a in candidates:
            m,l,_=comps['OLD',a]
            new=comps['NEW',a][0]
            grp=comps['A_GROUP',a][0]
            qualify=m>=.005 and l>0 and new>=-.01 and grp>=-.01
            assert science['candidates'][a]['eligible']==qualify
            if qualify:
                eligible.append(a)
            for task in TASKS:
                r=next(x for x in table_rows if x['task']==task and x['candidate']==a and x['baseline']=='T_B')
                assert all(close(x,r[k]) for x,k in zip(comps[task,a],('mean','low','high')))
        maximum=max((comps['OLD',a][0] for a in eligible),default=-np.inf)
        winner=next((a for a in eligible if comps['OLD',a][0]>=maximum-1e-12),None)
        assert science['winner']==winner
    else:
        a=science['winner']
        old,lower,_=comps['OLD',a]
        total,lo,_=compare('OLD',a,'T_OLD')
        gate=dict(OLD_incremental=old>=.005 and lower>0,OLD_total=total>0 and lo>0,
                  NEW_protection=comps['NEW',a][1]>=-.01,A_GROUP_protection=comps['A_GROUP',a][1]>=-.01)
        assert gate==science['passes']
        assert (science['status']=='PASS_INTERNAL_GAIN_CONFIRMATION')==all(gate.values())
        by_name={('OLD',a,'T_OLD'):compare('OLD',a,'T_OLD'),
                 ('OLD','T_B','T_OLD'):compare('OLD','T_B','T_OLD')}
        by_name.update({(t,a,'T_B'):comps[t,a] for t in TASKS})
        for r in science['comparisons']:
            expected=by_name[(r['task'],r['candidate'],r['baseline'])]
            assert all(close(x,r[k]) for x,k in zip(expected,('mean','low','high')))
    write(phase_path,dict(**read(phase_path),paired_decision_verified=True,science_status=science['status']))


def weighted_ranks(values, weights):
    order=np.argsort(values,kind='stable')
    starts=np.r_[0,1+np.flatnonzero(np.diff(values[order])!=0)]
    groups=np.searchsorted(values[order][starts],values)
    counts=np.add.reduceat(weights[:,order],starts,axis=1)
    ranks=np.cumsum(counts,axis=1)-counts/2+.5
    return ranks[:,groups]


def weighted_rho(y,p,w):
    a,b=weighted_ranks(y,w),weighted_ranks(p,w)
    n=w.sum(axis=1)
    a-=np.divide((a*w).sum(axis=1),n,out=np.zeros(len(n)),where=n!=0)[:,None]
    b-=np.divide((b*w).sum(axis=1),n,out=np.zeros(len(n)),where=n!=0)[:,None]
    den=np.sqrt((w*a*a).sum(axis=1)*(w*b*b).sum(axis=1))
    return np.divide((w*a*b).sum(axis=1),den,out=np.full(len(n),np.nan),where=den>0)


def descriptive(c,winner):
    from .worker import unit_folder
    summaries=[]
    rng=np.random.default_rng(c.plan['descriptive_statistical_seed'])
    for task in TASKS:
        items=c.splits['confirmation'][task]
        # Each original sequence (or group) receives one count shared over all splits.
        unit_key=c.groups if task=='A_GROUP' else c.ids
        all_keys=np.unique(np.concatenate([unit_key[s['test']] for s in items]))
        counts=rng.multinomial(len(all_keys),np.full(len(all_keys),1/len(all_keys)),size=2000)
        arms=[winner,'T_B']+(['T_OLD'] if task=='OLD' else [])
        sums={a:np.zeros(len(counts)) for a in arms}
        for item in items:
            te=item['test']
            w=counts[:,np.searchsorted(all_keys,unit_key[te])]
            for a in arms:
                folder=unit_folder(dict(phase='confirmation',task=task,split_seed=item['seed'],arm=a))
                with np.load(folder/'predictions.npz') as z:
                    sums[a]+=weighted_rho(z['truth'],z['prediction'],w)
        for a in arms[1:]:
            values=(sums[winner]-sums[a])/len(items)
            usable=np.isfinite(values)
            low,high=np.quantile(values[usable],[.025,.975]) if usable.any() else (None,None)
            summaries.append(dict(task=task,candidate=winner,baseline=a,
                unit='A_fragment' if task=='A_GROUP' else 'unique_sequence',
                unique_units=len(all_keys),draws=2000,valid=int(usable.sum()),low=low,high=high,
                scope='conditional_on_saved_fits_no_full_retraining_uncertainty'))
    write(OUT/'descriptive_resampling.json',summaries)


def show(v,signed=False):
    if v is None or v=='':
        return '缺失'
    return format(float(v),'+.6f' if signed else '.6f')


def md_table(header, lines):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in lines])


def report(c,status):
    load=lambda path:read(OUT/path) if (OUT/path).exists() else None
    b=load('bridge_decision.json')
    d=load('development_decision.json')
    q=load('confirmation_decision.json')
    ledger=load('call_ledger.json') or {'total':{},'by_phase':{}}
    f=load('feature_generation.json')
    final_recipe=load('final_candidate/recipe.json')
    head=['# 新增真实标签后的 Spearman 提升实验', '',f'任务 {TAG}。数值状态 **{("NOT_COMPLETE" if status=="NOT_COMPLETE" else "DONE")}**，科学决定 **{status}**。']
    if b:
        means=b['arm_mean']
        bmap={(r['candidate'],r['baseline']):r for r in b['comparisons']}
        head+=['',f'旧题同一401条查询中，H0为 {show(means["H0"])}，加900条的HN为 {show(means["HN"])}，配对变化 {show(bmap["HN","H0"]["mean"],True)}。'
                f'379条单独加入后HS为 {show(means["HS"])}，相对H0变化 {show(bmap["HS","H0"]["mean"],True)}。'
                f'共同加入时HNS为 {show(means["HNS"])}，在HN上再加379条的变化为 {show(bmap["HNS","HN"]["mean"],True)}。']
    else:
        head+=['','旧30划分的四臂数据收益尚缺正式预测。']
    if d:
        c_eligible=d['candidates']['T_C']['eligible']
        c_state='开发合格' if c_eligible else '开发未通过' if d['status']!='NOT_COMPLETE' else '开发矩阵不完整，判定未完成'
        head+=['',f'直接加入379条的T_C为独立候选，{c_state}。开发唯一候选为 {d["winner"] or "无"}。']
    if q:
        head+=['','确认判定 '+ '、'.join(f'{k}={"通过" if v else "未通过"}' for k,v in q['passes'].items())+'。']
    else:
        head+=['','相对T_B的增量收益、相对同划分T_OLD的总收益及两项新域保护尚无确认结果。']
    head+=['',f'最终科研候选为 {final_recipe["winner"] if final_recipe and status=="PASS_INTERNAL_GAIN_CONFIRMATION" else "无"}。'
           'D0+N的固定TabICL作为科研对照。']
    if b:
        head+=['','## 原30划分桥接','',md_table(['比较','配对均值','中位数','胜/平/负','95%配对区间'],
          [[f'{r["candidate"]}−{r["baseline"]}',show(r['mean'],True),show(r['median'],True),
            f'{r["wins"]}/{r["ties"]}/{r["losses"]}',f'[{show(r["low"])}, {show(r["high"])}]'] for r in b['comparisons']]),
          '',f'H0历史均值 {show(b["historical_baseline_check"]["old_mean"])}。'
          f'本次与历史的均值差 {show(b["historical_baseline_check"]["mean_difference"],True)}，'
          f'最大逐划分绝对差 {show(b["historical_baseline_check"]["maximum_seed_difference"])}。'
          f'新增N/S的交互差值 {show(b["interaction_mean"],True)}。']
    if d:
        pairs=rows(OUT/'paired_results.csv')
        head+=['','## 三类开发任务','',
          md_table(['任务','候选','对照','Sp配对均值','中位数','胜/平/负','配对区间'],
                   [[r['task'],r['candidate'],r['baseline'],show(r['mean'],True),show(r['median'],True),
                     f'{r["wins"]}/{r["ties"]}/{r["losses"]}',f'[{show(r["low"])}, {show(r["high"])}]'] for r in pairs]),
          '',f'外层评价完整 {d["completed"]}/{d["expected"]}。主比较使用精确分位数 0.05/18 与 1−0.05/18。'
          'OLD的T_B−T_OLD为N的数据收益，T_C−T_B为S的数据收益。'
          'P_B、F_B和五个单列候选为同数据方法收益，SUP−T_B为数据利用与组合流程收益。']
    if q:
        head+=['','## 条件确认','',md_table(['任务','候选','对照','均值差','95%配对区间'],
             [[r['task'],r['candidate'],r['baseline'],show(r['mean'],True),f'[{show(r["low"])}, {show(r["high"])}]'] for r in q['comparisons']]),
             '',f'外层评价完整 {q["completed"]}/{q["expected"]}。四项门槛采用联合通过规则。']
        if q['passes']['OLD_incremental'] and not q['passes']['OLD_total']:
            head+=['','增量收益通过，相对原方案总提升未确认。']
    description=load('descriptive_resampling.json')
    if description:
        head+=['','在保存预测上对唯一序列或唯一A进行2000次共享计数重采样，95%区间条件于已有拟合模型。','',
          md_table(['任务','对照','重采样单位','有效次数','95%描述区间'],
            [[r['task'],r['baseline'],r['unit'],r['valid'],f'[{show(r["low"])}, {show(r["high"])}]'] for r in description])]
    costs=c.costs
    head+=['','## 成本与完成状态','',
       md_table(['阶段','GPU模型进程','实际墙钟秒','退出码'],
                [[r['name'],r['GPU_model_worker'],f'{r["wall_seconds"]:.3f}',r['return_code']] for r in costs]),
       '',f'上下文尝试 {ledger["total"].get("contexts_attempted",0)}/4000，预测尝试 {ledger["total"].get("predicts_attempted",0)}/4100，'
       f'计费视图 {ledger["total"].get("views_charged",0)}/32800。'
       f'GPU模型进程累计占用 {sum(r["wall_seconds"] for r in costs if r["GPU_model_worker"])/3600:.3f} 小时。'
       '父级墙钟和单元内部计时单列。完整冷端到端耗时缺失。']
    if f:
        head+=['',f'特征生成复用D0缓存 {f["D0_reused_rows"]} 条，新增计算 {f["new_rows"]} 条，'
               f'NUPACK pairs {f["pairs"]} 次、参考结构概率 {f["probability"]} 次。'
               f'特征生成墙钟 {f["wall_seconds"]:.3f} 秒，CPU累计 {f["CPU_seconds"]:.3f} 秒。']
    if c.faults:
        head+=['','未完成阶段及实际失败详见 execution_complete.json。']
    head+=['','## 证据与边界','',
        '训练与查询按 shared_splits.json 及 row_identity.csv 还原。units 目录保留训练索引、测试ID、原尺度预测、模型视图、SUP内折及成本。'
        '独立复核从保存数组重算排名与配对决定，模型调用为零。',
        '', '本轮划分来自同一批固定表，split_randomness_CI 表示划分稳定性。五个单列曾在D0上筛查。'
        'R100已用于此前冻结外测，本轮无新盲外测。S的选样来源细节、物理单位字符串及独立测量QC材料仍缺。'
        '30°C为原暂定NUPACK条件。0.60仍是后续研究目标。']
    (OUT/'结果报告.md').write_text('\n'.join(head)+'\n',encoding='utf-8')


def finish(c,status):
    for phase in ('preflight','bridge','final'):
        if (OUT/'units'/phase).exists():
            check_phase(c,phase)
    if status!='NOT_COMPLETE' and (OUT/'confirmation_decision.json').exists():
        q=read(OUT/'confirmation_decision.json')
        descriptive(c,q['winner'])
    report(c,status)
    return status
