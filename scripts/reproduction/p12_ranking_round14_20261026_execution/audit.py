"""Independent saved-state, split, selection, prediction and cost acceptance."""
import json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from sklearn.model_selection import train_test_split,GroupShuffleSplit,KFold,GroupKFold
from .common import ROOT,REPORT,FLOWS,CAPS,read,write,frame,plan


def independent_metrics(y,p,ix,energy):
    if not np.isfinite(p).all() or np.ptp(y)==0:raise ValueError('undefined_or_missing_metrics')
    truth=np.lexsort((ix,np.round(y,12)));order=np.lexsort((ix,np.round(p,12)));k=int(np.ceil(len(y)/10))
    result={'spearman':0. if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
            'top10_recall':len(set(truth[:k])&set(order[:k]))/k,
            'best10_regret':float(min(y[order[:10]])-min(y))}
    if energy:result.update(mae=float(abs(y-p).mean()),rmse=float(np.sqrt(np.mean((y-p)**2))))
    return result


def main():
    started=time.perf_counter();df=frame();p=plan();y=df.gbsa.to_numpy(float);seq=df.Sequence.tolist();ids=df.candidate_id.to_numpy()
    x=np.load(REPORT/'inputs/P12.npy');codes=x.reshape(2004,12,4).argmax(2);groups=df.Sequence.str[114:119].to_numpy()
    assert x.shape==(2004,48)
    from .common import Budget
    ledger=Budget().check();assert ledger['attempts']==ledger['completed']==CAPS
    rows=[];distance_rows=[];selections=[];checks=0;pair_cache={};main_replay_differences=[]
    all_seeds=list(range(151001,151031))+list(range(153001,153031))
    for seed in all_seeds:
        s=read(REPORT/'splits'/f'{seed}.json');train=np.array(s['train']);test=np.array(s['test'])
        if seed<153000:
            tr,te=train_test_split(np.arange(2004),test_size=.2,random_state=seed)
            folds=KFold(3,shuffle=True,random_state=seed+400000).split(tr)
        else:
            tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(np.arange(2004),groups=groups))
            folds=GroupKFold(3).split(tr,groups=groups[tr])
            assert not set(groups[tr])&set(groups[te])
        assert np.array_equal(tr,train) and np.array_equal(te,test)
        expected_inner=[{'train':tr[a].tolist(),'validation':tr[b].tolist()} for a,b in folds]
        assert expected_inner==s['inner'];checks+=3
        dist=(codes[test,None,:]!=codes[train][None,:,:]).sum(2).min(1)
        assert np.array_equal(dist,s['distance']);checks+=1
        predictions={}
        for arm in FLOWS:
            name=f"{s['phase']}_{seed}_{arm}";z=pd.read_csv(REPORT/'cells'/(name+'.csv'),float_precision='round_trip');meta=read(REPORT/'cells'/(name+'.json'))
            assert np.array_equal(z.canonical_index,test) and np.array_equal(z.candidate_id.to_numpy(),ids[test])
            assert np.array_equal(z.truth.to_numpy(),y[test]) and np.array_equal(z.min_train_hamming,dist)
            pred=z.prediction.to_numpy();computed=independent_metrics(y[test],pred,test,arm not in ['R','F_EQ'])
            for key,value in computed.items():assert np.isclose(value,meta[key],atol=1e-10,rtol=1e-10),(name,key)
            if arm in ['R','F_EQ']:assert 'mae' not in meta and 'rmse' not in meta
            predictions[arm]=pred;rows.append(meta);checks+=len(computed)+4
            for label,mask in [('0',dist==0),('1',dist==1),('2',dist==2),('>=3',dist>=3)]:
                n=int(mask.sum());current={'seed':seed,'phase':s['phase'],'flow':arm,'distance':label,'n':n,'status':'COMPLETE' if n>=20 else 'UNDEFINED_SMALL_N'}
                if n>=20:current.update(independent_metrics(y[test][mask],pred[mask],test[mask],arm not in ['R','F_EQ']))
                distance_rows.append(current)
        fusion=sum(rankdata(predictions[arm])/len(test) for arm in ['XGB','CatBoost','RF'])/3
        assert np.array_equal(fusion,predictions['F_EQ']);checks+=1

    import torch
    from sklearn.preprocessing import StandardScaler
    fit_count=0
    for role,seeds in [('main',all_seeds),('audit',p['budgets']['development_independent_repeat_seeds'])]:
        for seed in seeds:
            s=read(REPORT/'splits'/f'{seed}.json')
            for objective in ['M','R']:
                root=REPORT/'fit_states'/role/str(seed)/objective;selection=read(root/'selection.json');records=selection['records']
                assert len(records)==12
                means=[]
                for g in range(4):
                    current=[r for r in records if r['grid_index']==g];assert len(current)==3 and {r['fold'] for r in current}=={0,1,2}
                    scores=[]
                    for record in current:
                        f=record['fold'];ix=np.array(s['inner'][f]['validation']);a=np.load(root/f'C{g}_fold{f}'/'prediction.npz')
                        assert np.array_equal(a['canonical_index'],ix)
                        value=independent_metrics(y[ix],a['prediction'],ix,False)['spearman']
                        assert np.isclose(record['spearman'],value,atol=1e-12,rtol=1e-12);scores.append(value)
                    means.append(float(np.mean(scores)))
                chosen=next(g for g,v in enumerate(means) if max(means)-v<=1e-12)
                assert chosen==selection['selected_grid_index'] and np.allclose(means,selection['inner_means'],atol=1e-12,rtol=1e-12)
                if role=='main':selections.append({'seed':seed,'phase':s['phase'],'flow':objective,'selected_grid_index':chosen,**{f'C{i}_inner_mean':v for i,v in enumerate(means)}})
                for folder in sorted(d for d in root.iterdir() if d.is_dir()):
                    result=read(folder/'result.json');a=np.load(folder/'training_arrays.npz');initial=np.load(folder/'initial_parameters.npz');final=np.load(folder/'final_parameters.npz')
                    tr=np.array(a['train_indices']);query=np.array(a['query_indices']);part='final' if folder.name=='final' else folder.name.split('_')[-1]
                    expected_train=np.array(s['train'] if part=='final' else s['inner'][int(part[4:])]['train'])
                    expected_query=np.array(s['test'] if part=='final' else s['inner'][int(part[4:])]['validation'])
                    assert np.array_equal(tr,expected_train) and np.array_equal(query,expected_query) and not set(tr)&set(query)
                    assert sum(initial[k].size for k in initial.files)==14593 and sum(final[k].size for k in final.files)==14593
                    assert result['updates']==result['training_forwards']==result['dropout_calls']==1200 and result['sequence_exposures']==153600
                    raw=x[tr].astype(np.float64);mean=raw.mean(0);scale=raw.std(0);scale[scale==0]=1
                    assert np.allclose(a['x_mean'],mean,atol=1e-12,rtol=1e-12) and np.allclose(a['x_scale'],scale,atol=1e-12,rtol=1e-12)
                    if objective=='M':assert np.allclose(a['target_stats'],[y[tr].mean(),y[tr].std(ddof=0)],atol=1e-12,rtol=1e-12)
                    fit_seed=seed*10+(0 if part=='final' else int(part[4:])+1)
                    key=(seed,part)
                    if key not in pair_cache:
                        gen=np.random.default_rng(fit_seed+10_000_000);schedule=np.stack([gen.choice(len(tr),128,replace=False) for _ in range(1200)])
                        pair_cache[key]={'schedule':schedule,'train':tr}
                    cached=pair_cache[key];assert np.array_equal(tr,cached['train']) and np.array_equal(a['schedule'],cached['schedule'])
                    trace=read(folder/'training_trace.json');assert len(trace)==1200 and [r['update'] for r in trace]==list(range(1,1201))
                    assert result['clipped_steps']==sum(r['gradient_norm_before_clip']>5 for r in trace)
                    if objective=='R':
                        if 'packed' not in cached:
                            seen=np.zeros((len(tr),len(tr)),bool);presented=0;zero_steps=0;li,ri=np.triu_indices(128,1)
                            for batch in cached['schedule']:
                                valid=y[tr[batch[li]]]!=y[tr[batch[ri]]]
                                aa=np.minimum(batch[li[valid]],batch[ri[valid]]);bb=np.maximum(batch[li[valid]],batch[ri[valid]])
                                seen[aa,bb]=True;presented+=int(valid.sum());zero_steps+=int(not valid.any())
                            cached.update(packed=np.packbits(seen[np.triu_indices(len(tr),1)]),presented=presented,distinct=int(seen.sum()),zero_steps=zero_steps)
                        assert np.array_equal(a['seen_pairs_packed'],cached['packed']) and result['valid_pair_presentations']==cached['presented'] and result['distinct_pairs']==cached['distinct'] and result['zero_pair_steps']==cached['zero_steps']
                        matched=root.parent/'M'/folder.name;mi=np.load(matched/'initial_parameters.npz');ma=np.load(matched/'training_arrays.npz')
                        assert all(np.array_equal(mi[k],initial[k]) for k in initial.files) and np.array_equal(ma['dropout_cuda_rng'],a['dropout_cuda_rng'])
                    state=torch.load(folder/'fitted_state.pt',map_location='cpu',weights_only=False)
                    assert state['updates']==1200 and all(float(v['step'])==1200 for v in state['optimizer']['state'].values())
                    assert all(np.array_equal(t.numpy(),final[k]) for k,t in state['parameters'].items())
                    prediction=np.load(folder/'prediction.npz')
                    assert np.array_equal(prediction['canonical_index'],query)
                    expected=prediction['raw_network_score']*state['target_std']+state['target_mean'] if objective=='M' else prediction['raw_network_score']
                    assert np.array_equal(prediction['prediction'],expected)
                    if role=='audit':
                        primary=REPORT/'fit_states/main'/str(seed)/objective/folder.name
                        before=np.load(primary/'prediction.npz');weights=np.load(primary/'final_parameters.npz')
                        assert np.allclose(before['prediction'],prediction['prediction'],atol=1e-5,rtol=1e-5)
                        assert all(np.allclose(weights[k],final[k],atol=1e-5,rtol=1e-5) for k in weights.files)
                        main_replay_differences.append(float(np.max(abs(before['prediction']-prediction['prediction']))))
                    fit_count+=1;checks+=15
            print('audited private fits',role,seed,flush=True)
    assert fit_count==1716
    del pair_cache
    import joblib
    sys.path.insert(0,str(ROOT/p['reuse']['TabICL_public_model']['source_path']/'src'))
    from scripts.reproduction.ernie_round13_B_recovery1_20261026.audit import audit_state
    for role,seeds in [('main',all_seeds),('audit',p['budgets']['development_independent_repeat_seeds'])]:
        for seed in seeds:
            s=read(REPORT/'splits'/f'{seed}.json');tr=np.array(s['train']);te=np.array(s['test']);folder=REPORT/'T_states'/role/str(seed)
            saved=np.load(folder/'views.npz');state=joblib.load(folder/'fitted_state.joblib')
            audit_state(state,x,y,tr,te,seed,folder/'views.npz',saved['prediction']);checks+=12
    for path in (REPORT/'resources').glob('*_process.json'):
        r=read(path);assert r['includes_interpreter_startup_CPU'] and r['full_child_CPU_seconds']>=0
        if r['gpu_action']:assert r['GPU_memory_samples']>0 and r['full_GPU_process_peak_GiB'] is not None and r['full_GPU_process_peak_GiB']<=8
        assert r['process_tree_peak_RSS_GiB']<=16;checks+=3
    replays=list((REPORT/'tree_replays').glob('*.json'));assert len(replays)==198
    for path in replays:
        record=read(path);s=read(REPORT/'splits'/f"{record['seed']}.json");z=np.load(path.with_suffix('.npz'))
        original=pd.read_csv(REPORT/'cells'/f"{s['phase']}_{record['seed']}_{record['arm']}.csv",float_precision='round_trip')
        assert np.array_equal(z['canonical_index'],np.array(s['test'])[:record['n_query']])
        assert np.allclose(z['prediction'],original.prediction.to_numpy()[:record['n_query']],atol=1e-10,rtol=1e-10);checks+=2
    assert len(rows)==420
    pd.DataFrame(rows).to_csv(REPORT/'development_metrics.csv',index=False,float_format='%.17g')
    pd.DataFrame(distance_rows).to_csv(REPORT/'distance_metrics.csv',index=False,float_format='%.17g')
    pd.DataFrame(selections).to_csv(REPORT/'selection_summary.csv',index=False,float_format='%.17g')
    write(REPORT/'independent_audit.json',{'status':'PASS_COMPLETE_DEVELOPMENT_AUDIT','checks':checks,'prediction_outputs':420,'MLP_fit_states':fit_count,
        'max_MLP_replay_prediction_difference':max(main_replay_differences),'additional_model_calls':0,
        'fixed_T_state_audit_reused':'scripts/reproduction/ernie_round13_B_recovery1_20261026/audit.py:audit_state',
        'elapsed_seconds':time.perf_counter()-started})
    analyze(pd.DataFrame(rows),ledger)


def analyze(metrics,ledger):
    p=plan();rng=np.random.default_rng(p['comparisons']['bootstrap_rng']);resamples=rng.integers(0,30,(20000,30));paired=[]
    for phase in ['random','group']:
        data=metrics[metrics.phase==phase]
        for baseline in ['T','M']:
            for metric in ['spearman','top10_recall','best10_regret']:
                a=data[data.flow=='R'].sort_values('seed')[metric].to_numpy();b=data[data.flow==baseline].sort_values('seed')[metric].to_numpy();delta=a-b
                draws=delta[resamples].mean(1);low,high=np.quantile(draws,[.0125,.9875]);quality=-delta if metric=='best10_regret' else delta
                paired.append({'phase':phase,'comparison':'R-'+baseline,'metric':metric,'n_pairs':30,'mean':float(delta.mean()),'median':float(np.median(delta)),
                    'ci_low':float(low),'ci_high':float(high),'confidence':.975,'wins':int((quality>1e-12).sum()),'ties':int((abs(quality)<=1e-12).sum()),'losses':int((quality< -1e-12).sum()),
                    'primary_corrected_family':phase=='random' and metric=='spearman','direction':'candidate-minus-baseline; regret lower is better'})
    write(REPORT/'paired_results.json',{'status':'COMPLETE','comparisons':paired,'bootstrap_resamples':20000,'common_resampling_for_primary_family':True,
        'evidence':'dependent repeated partitions of one table, not independent external validation'})
    def pair(phase,metric,baseline='T'):return next(r for r in paired if r['phase']==phase and r['metric']==metric and r['comparison']=='R-'+baseline)
    costs=[];feature=read(REPORT/'inputs/feature_costs.json')
    for seed in list(range(151001,151031))+list(range(153001,153031)):
        c=read(REPORT/'resources'/f'main_{seed}_GPU_body.json');process=read(REPORT/'resources'/f'main_{seed}_gpu_process.json')
        overhead=max(0.,process['wall_seconds']-c['process_wall_seconds']);common=c['setup_common_wall_seconds']+overhead+feature['P12_full_table_seconds']
        r=common+c['objectives']['R']['complete_private_wall_seconds'];m=common+c['objectives']['M']['complete_private_wall_seconds'];t=common+c['T_private_wall_seconds']
        costs.append({'seed':seed,'phase':'random' if seed<153000 else 'group','R_complete_cold_seconds':r,'M_complete_cold_seconds':m,'T_complete_cold_seconds':t,'R_over_T':r/t,'common_cold_cost_charged_each':common})
    pd.DataFrame(costs).to_csv(REPORT/'cold_costs_by_seed.csv',index=False,float_format='%.17g')
    endpoints=[]
    for seed in p['budgets']['development_timing_seeds']:
        for arm in ['M','R','T']:
            for n in [1,401]:
                r=read(REPORT/'resources'/f'timing_{seed}_{arm}_{n}_process.json');body=read(REPORT/'timing_predictions'/f'timing_{seed}_{arm}_{n}.json')
                endpoints.append({'seed':seed,'flow':arm,'n_query':n,'complete_end_to_end_seconds':r['wall_seconds'],'resident_forward_seconds':body['resident_forward_seconds'],
                     'full_startup_CPU_seconds':r['full_child_CPU_seconds'],'full_GPU_process_peak_GiB':r['full_GPU_process_peak_GiB']})
    write(REPORT/'endpoint_timings.json',{'status':'COMPLETE','rows':endpoints})
    ratio=float(np.median([r['R_over_T'] for r in costs]));one=max(r['complete_end_to_end_seconds'] for r in endpoints if r['flow']=='R' and r['n_query']==1);many=max(r['complete_end_to_end_seconds'] for r in endpoints if r['flow']=='R' and r['n_query']==401)
    main=pair('random','spearman');mech=pair('random','spearman','M');group=pair('group','spearman')
    gates={'random_delta_min_005':main['mean']>=.005,'random_975_lower_positive':main['ci_low']>0,'random_win_min_60':main['wins']/30>=.6,
        'random_top10_delta_min_minus001':pair('random','top10_recall')['mean']>=-.01,'random_regret_increase_max_05':pair('random','best10_regret')['mean']<=.5,
        'group_spearman_delta_min_minus001':group['mean']>=-.01,'group_top10_delta_min_minus002':pair('group','top10_recall')['mean']>=-.02,
        'group_regret_increase_max_1':pair('group','best10_regret')['mean']<=1.,'complete_predictions_selection_states_audit':True,
        'median_cold_ratio_max50':ratio<=50,'single_e2e_max60':one<=60,'query401_e2e_max60':many<=60}
    mean=float(metrics[(metrics.phase=='random')&(metrics.flow=='R')].spearman.mean());all_pass=all(gates.values())
    decision={'status':'COMPLETE_CONFIRMATION_ELIGIBLE_ONLY' if all_pass and mean>=.60 else 'COMPLETE_NO_PROMOTION',
        'gates':gates,'overall_gates_pass':all_pass,'ranking_gain_supported':all(gates[k] for k in ['random_delta_min_005','random_975_lower_positive','random_win_min_60']),
        'objective_adaptation_supported':mech['mean']>=.005 and mech['ci_low']>0 and mech['wins']/30>=.6,
        'mechanism_required_for_confirmation':False,'random_R_mean_spearman':mean,'confirmation_mean_entry_met':mean>=.6,
        'confirmation_eligible':all_pass and mean>=.6,'confirmation_authorized':False,'confirmation_started':False,
        'independent_audit_complete':True,'independent_audit':'PASS_COMPLETE_DEVELOPMENT_AUDIT','formal_mainline_changed':False,
        'retained_mainline':['fixed XGB+P12','original equal-rank three-member fusion'],
        'TabICL_identity':'research strong control, not 100-seed-confirmed release',
        'costs':{'median_seedwise_R_over_T':ratio,'R_single_e2e_max_seconds':one,'R_query401_e2e_max_seconds':many},
        'budget':ledger,'round12':'CLOSED_FAILED_IMPLEMENTATION','round13':'COMPLETE_NO_PROMOTION','evidence':'same-table dependent repeated partitions; not external validation'}
    write(REPORT/'stage_decision.json',decision)
    physical=[read(f) for f in (REPORT/'resources').glob('*_process.json')]
    write(REPORT/'complete_cost_summary.json',{'status':'COMPLETE_RESOURCE_ACCOUNTING','full_child_CPU_seconds':sum(r['full_child_CPU_seconds'] for r in physical),
        'sum_process_wall_seconds':sum(r['wall_seconds'] for r in physical),'GPU_stage_wall_seconds':ledger['GPU_stage_wall_seconds'],
        'full_GPU_process_peak_GiB':max(r['full_GPU_process_peak_GiB'] for r in physical if r['full_GPU_process_peak_GiB'] is not None),
        'host_process_tree_peak_RSS_GiB':max(r['process_tree_peak_RSS_GiB'] for r in physical),
        'sampling_resolution':'20ms target interval; each action records maximum actual gap; sampled maximum includes CUDA context',
        'historical_synthetic_missing_values':'not reconstructed; original missing values retained',
        'cold_flow_costs':'per-seed full common startup charged separately to each independent deployment, plus that flow private search/refit/predict; no amortization over60',
        'overlapping_components':'private cells, cold-flow charges and physical process rows overlap; do not sum all categories'})
    write_report(metrics,paired,decision)


def write_report(metrics,paired,decision):
    target=ROOT/'docs'/'汇报'/'第十四轮P12排序目标适配实验报告_20261026.md'
    if target.exists():target=target.with_name('第十四轮P12排序目标适配实验报告_20261026_执行1.md')
    lines=['# 第十四轮P12排序目标适配实验报告','',f"状态：**{decision['status']}**。",'',
        '固定48→128→64→1、14,593参数MLP的平方误差M和成对logistic R完成30随机及30第一片段分组开发。TabICLv2＋P12为同划分研究强对照T；保留固定XGB＋P12及原三成员等权秩融合参照。',
        '', '## 排序与顶部发现','', '| 划分 | 流程 | 平均Spearman | top10%召回 | best10 regret |','|---|---|---:|---:|---:|']
    for phase in ['random','group']:
        for arm in FLOWS:
            a=metrics[(metrics.phase==phase)&(metrics.flow==arm)]
            lines.append(f"| {phase} | {arm} | {a.spearman.mean():.6f} | {a.top10_recall.mean():.6f} | {a.best10_regret.mean():.6f} |")
    lines+=['','## 两项校正主要比较','','| 比较 | 平均ΔSpearman | 97.5%配对区间 | 胜/平/负 |','|---|---:|---|---|']
    for r in paired:
        if r['primary_corrected_family']:lines.append(f"| {r['comparison']} | {r['mean']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    lines+=['','两项随机Spearman比较统一Bonferroni校正，使用20,000次共同种子重采样。R−T判断整体强对照收益；R−M判断各自训练内选择的目标适配流程收益，不能孤立归因于损失公式。机制比较不额外阻挡确认资格。',
        '', '## 成本、完整性与阶段决定','',f"随机R平均Spearman为{decision['random_R_mean_spearman']:.6f}；整体门槛通过：{decision['overall_gates_pass']}；目标适配证据：{decision['objective_adaptation_supported']}；确认资格：{decision['confirmation_eligible']}。",
        '',f"逐种子完整冷流程R/T比值中位数为{decision['costs']['median_seedwise_R_over_T']:.3f}。三个预定种子的R单条/401条端到端最大值分别为{decision['costs']['R_single_e2e_max_seconds']:.3f}/{decision['costs']['R_query401_e2e_max_seconds']:.3f}秒，包含进程启动、状态恢复、P12与输出。",
        '', '全生命周期CPU使用OS wait4子进程rusage，含解释器启动和导入；完整GPU进程显存使用NVML按PID采样，含CUDA上下文。每动作记录20ms目标采样间隔及实际最大采样间隙，采样峰值不是连续时间上确界。历史合成测量缺失值保留。',
        '', '完整训练内搜索、最终拟合、状态与预测独立验收；未完成单元不能晋级。实际调用账、逐组件成本、距离分层、完整选择记录及审计见独立结果目录。缺失或小分层样本不填0，R与秩融合不赋能量单位、不计算能量MAE/RMSE。',
        '', '本批没有启动100种子确认或算法实验，没有创建监控。开发收益、0.60确认入口和正式发布身份分别记录；TabICL尚未完成100种子确认，固定XGB＋P12及原融合的发布身份不变。',
        '', '## 证据与局限','', '全部证据来自当前2004条149nt同一张表的重复划分，不是独立外部验证；测试样本重复出现不能计为新增独立样本。没有标签重复性证据，不估计噪声上限。',
        '', f'- [机读阶段决定](../../reports/{REPORT.name}/stage_decision.json)',f'- [两项比较与次要指标](../../reports/{REPORT.name}/paired_results.json)',f'- [逐预测指标](../../reports/{REPORT.name}/development_metrics.csv)',f'- [训练距离分层](../../reports/{REPORT.name}/distance_metrics.csv)',f'- [训练内选参](../../reports/{REPORT.name}/selection_summary.csv)',f'- [逐种子完整冷成本](../../reports/{REPORT.name}/cold_costs_by_seed.csv)',f'- [端到端计时](../../reports/{REPORT.name}/endpoint_timings.json)',f'- [完整资源账](../../reports/{REPORT.name}/complete_cost_summary.json)',f'- [独立审计](../../reports/{REPORT.name}/independent_audit.json)',f'- [正式冻结配置](../../configs/experiments/{REPORT.name}/frozen_plan.json)']
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    write(REPORT/'report_location.json',{'path':str(target.relative_to(ROOT))})
