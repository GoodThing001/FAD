"""Independent saved-array review, coverage and descriptive paired curves."""
import csv,json,sys,time
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from .common import ROOT,CFG,OUT,read,write

NAMES=['spearman','top10_recall','best10_regret','mae','rmse']
LEVELS=['100','200','400','800','FULL']


def calculate(y,p,ix,minimum=0):
    if not len(y):return {name:None for name in NAMES}
    observed=np.lexsort((ix,np.round(y,12)));selected=np.lexsort((ix,np.round(p,12)));top=int(np.ceil(len(y)*.1))
    rho=None if len(y)<minimum else (0. if y.max()==y.min() or p.max()==p.min() else float(pearsonr(rankdata(y),rankdata(p))[0]))
    return dict(spearman=rho,top10_recall=len(set(observed[:top]).intersection(selected[:top]))/top,
        best10_regret=float(np.min(y[selected[:10]])-np.min(y)),mae=float(np.average(np.abs(y-p))),rmse=float(np.sqrt(np.average((y-p)**2))))


def main():
    p=read(CFG/'frozen_plan.json');schedule=read(OUT/'nested_schedule.json');splits=read(CFG/'shared_outer_splits.json')
    data=pd.read_csv(ROOT/p['data_path']);y=data.gbsa.to_numpy(float);z=np.load(ROOT/p['feature_cache']);codes=z['codes'];X=z['P']
    distances=np.zeros((2004,2004),np.uint8)
    for column in range(12):distances+=(codes[:,column,None]!=codes[None,:,column])
    frag1=data.Sequence.str[114:119].to_numpy();frag2=data.Sequence.str[132:139].to_numpy()
    metrics=[];coverage=[];strata=[];costs=[];predictions=[];unexecutable=[];replay=[]
    for key,item in schedule.items():
        seed=int(key);phase=item['phase'];te=np.asarray(splits[key]['test'])
        sequence=np.random.SeedSequence([202610271700,seed])
        assert np.array_equal(item['permutation'],np.random.default_rng(sequence).permutation(splits[key]['train']))
        assert item['seed_mapping']['derived_uint32']==int(sequence.generate_state(1,dtype=np.uint32)[0])
        for level in LEVELS:
            folder=OUT/'main'/key/level
            if item['levels'][level] is None:
                assert (folder/'UNEXECUTABLE.json').exists();unexecutable.append({'seed':seed,'level':level,'reason':'size exceeds available outer training'});continue
            assert (folder/'COMPLETE.json').exists(),str(folder)
            tr=np.asarray(item['levels'][level]);inputs=np.load(folder/'exact_inputs.npz');v=np.load(folder/'prediction.npz');stat=np.load(folder/'training_statistics.npz')
            assert np.array_equal(inputs['train'],tr) and np.array_equal(inputs['test'],te)
            assert np.array_equal(inputs['X_train'],X[tr]) and np.array_equal(inputs['X_query'],X[te])
            assert np.array_equal(inputs['y_train'],y[tr]) and np.array_equal(inputs['truth'],y[te]) and np.array_equal(v['truth'],y[te])
            assert inputs['train_candidate_id'].tolist()==data.candidate_id.iloc[tr].tolist() and inputs['query_candidate_id'].tolist()==data.candidate_id.iloc[te].tolist()
            assert set(tr)<=set(splits[key]['train']) and not set(tr)&set(te)
            if phase=='group':assert not set(frag1[tr])&set(frag1[te])
            prediction=v['prediction'];raw=v['raw_views'];assert prediction.shape==te.shape and raw.shape==(8,len(te))
            assert np.isfinite(prediction).all() and np.isfinite(raw).all() and np.allclose(raw.mean(0),prediction,atol=1e-6,rtol=1e-6)
            assert np.allclose(v['scaled_views']*stat['actual_scale'][0]+stat['actual_mean'][0],raw,atol=1e-5,rtol=1e-5)
            target=y[tr].astype(np.float32).astype(float)
            assert np.allclose(stat['actual_mean'],[target.mean()],atol=1e-12,rtol=1e-12)
            assert np.allclose(stat['actual_scale'],[target.std()],atol=1e-12,rtol=1e-12)
            assert np.array_equal(stat['active_mask'],np.ptp(X[tr],axis=0)!=0)
            result=calculate(y[te],prediction,te);record=read(folder/'record.json')
            assert all(np.isclose(result[k],record['metrics'][k],atol=1e-10,rtol=1e-10) for k in NAMES)
            base={'seed':seed,'phase':phase,'level':level,'n_train':len(tr),'n_test':len(te)}
            metrics.append(dict(base,**result));costs.append(dict(base,**record['cost'],
                unit_execution_wall_seconds=record['unit_execution_wall_seconds'],unit_execution_CPU_seconds=record['unit_execution_CPU_seconds'],
                runtime_setup_seconds_separate=record['runtime_setup_seconds_separate'],standalone_measured_component_seconds=record['standalone_measured_component_seconds'],
                cold_process_E2E_seconds=None,cost_scope=record['standalone_component_scope']))
            d=distances[np.ix_(te,tr)].min(1);seen1=np.isin(frag1[te],frag1[tr]);seen2=np.isin(frag2[te],frag2[tr])
            assert (d>=1).all()
            train_pairs=set(zip(frag1[tr],frag2[tr]));seen_pairs=np.array([(a,b) in train_pairs for a,b in zip(frag1[te],frag2[te])])
            coverage.append(dict(base,unique_fragment1=len(set(frag1[tr])),unique_fragment2=len(set(frag2[tr])),unique_fragment_pairs=len(train_pairs),
                test_fragment1_seen_fraction=float(seen1.mean()),test_fragment2_seen_fraction=float(seen2.mean()),test_fragment_pair_seen_fraction=float(seen_pairs.mean()),
                minimum_hamming_mean=float(d.mean()),distance1_rows=int((d==1).sum()),distance2_rows=int((d==2).sum()),distance_ge3_rows=int((d>=3).sum())))
            np.savez_compressed(folder/'descriptive_coverage.npz',minimum_train_hamming=d,first_fragment_seen=seen1,second_fragment_seen=seen2,fragment_pair_seen=seen_pairs)
            for label,mask in [('distance1',d==1),('distance2',d==2),('distance_ge3',d>=3),('first_fragment_seen',seen1),('first_fragment_unseen',~seen1)]:
                strata.append(dict(base,stratum=label,n=int(mask.sum()),**calculate(y[te][mask],prediction[mask],te[mask],minimum=20),
                    correlation_status='DESCRIPTIVE' if mask.sum()>=20 else 'TOO_FEW_ROWS_FOR_CORRELATION'))
            for i,index in enumerate(te):predictions.append(dict(base,canonical_index=int(index),candidate_id=data.candidate_id.iloc[index],
                gbsa=float(y[index]),prediction=float(prediction[i]),minimum_train_hamming=int(d[i]),first_fragment_seen=bool(seen1[i])))
        if seed in p['repeat_seeds']:
            original=OUT/'main'/key/'FULL';again=OUT/'repeat'/key/'FULL';assert (again/'COMPLETE.json').exists()
            v=np.load(original/'prediction.npz');w=np.load(again/'prediction.npz');a=np.load(original/'exact_inputs.npz');b=np.load(again/'exact_inputs.npz')
            assert all(np.array_equal(a[k],b[k]) for k in a.files)
            assert np.allclose(v['prediction'],w['prediction'],atol=1e-5,rtol=1e-5) and np.allclose(v['raw_views'],w['raw_views'],atol=1e-5,rtol=1e-5)
            s=np.load(original/'training_statistics.npz');t=np.load(again/'training_statistics.npz');assert all(np.array_equal(s[k],t[k]) for k in s.files)
            replay.append({'seed':seed,'phase':phase,'max_prediction_difference':float(abs(v['prediction']-w['prediction']).max()),
                'max_view_difference':float(abs(v['raw_views']-w['raw_views']).max()),'exact_inputs_and_training_statistics_equal':True,'atol':1e-5,'rtol':1e-5})
    frame=pd.DataFrame(metrics);assert len(frame)==300-len(unexecutable)
    frame.to_csv(OUT/'metrics_per_unit.csv',index=False);pd.DataFrame(costs).to_csv(OUT/'cost_per_unit.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'coverage_per_unit.csv',index=False);pd.DataFrame(strata).to_csv(OUT/'distance_and_fragment_strata.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'predictions_long.csv',index=False);pd.DataFrame(replay).to_csv(OUT/'independent_FULL_repeats.csv',index=False)
    write(OUT/'unexecutable_units.json',unexecutable)
    # A single saved resampling schedule, applied separately to the two tasks.
    sample=np.random.default_rng(202610271701).integers(0,30,(20000,30));np.save(OUT/'bootstrap_seed_indices.npy',sample)
    summaries=[];paired=[]
    for phase in ['random','group']:
        part=frame[frame.phase==phase]
        for level in LEVELS:
            values=part[part.level==level].sort_values('seed');row={'phase':phase,'level':level,'seeds':len(values),
                'mean_n_train':float(values.n_train.mean()),'min_n_train':int(values.n_train.min()),'max_n_train':int(values.n_train.max())}
            for name in NAMES:
                numbers=values[name].to_numpy();row[name]=float(numbers.mean())
                lo,hi=np.quantile(numbers[sample].mean(1),[.025,.975]) if len(numbers)==30 else (None,None)
                row[name+'_CI_low']=float(lo) if lo is not None else None;row[name+'_CI_high']=float(hi) if hi is not None else None
            summaries.append(row)
        for lower,higher in zip(LEVELS[:-1],LEVELS[1:]):
            a=part[part.level==lower].set_index('seed').sort_index();b=part[part.level==higher].set_index('seed').sort_index();assert a.index.equals(b.index)
            for name in NAMES:
                delta=(b[name]-a[name]).to_numpy();low,high=np.quantile(delta[sample].mean(1),[.025,.975]);sign=1 if name in ['spearman','top10_recall'] else -1
                paired.append({'phase':phase,'from_level':lower,'to_level':higher,'metric':name,'seeds':len(delta),
                    'mean_delta_larger_minus_smaller':float(delta.mean()),'median_delta':float(np.median(delta)),
                    'CI_95_low':float(low),'CI_95_high':float(high),'wins':int((sign*delta>1e-12).sum()),
                    'ties':int((abs(delta)<=1e-12).sum()),'losses':int((sign*delta< -1e-12).sum()),
                    'favorable_delta':'positive' if sign==1 else 'negative','interval_scope':'descriptive paired repeated splits; no promotion or sample-size guarantee'})
    summary=pd.DataFrame(summaries);pair=pd.DataFrame(paired)
    summary.to_csv(OUT/'learning_curve_summary.csv',index=False);pair.to_csv(OUT/'adjacent_paired_results.csv',index=False)
    ledger=read(OUT/'call_ledger.json')
    assert ledger['contexts_attempted']==ledger['contexts_completed']==ledger['predicts_attempted']==ledger['predicts_completed']==306
    assert ledger['views_charged']==ledger['views_completed']==2448 and len(replay)==6
    write(OUT/'independent_array_audit.json',{'status':'PASS_SAVED_ARRAYS_AND_SCOPE','main_units':len(frame),'FULL_repeats':6,
        'exact_outer_and_nested_indices':True,'candidate_truth_and_training_only_statistics':True,'all_metrics_and_eight_view_means':True,
        'query_truth_not_in_training_or_selection':True,'additional_model_calls':0,'call_ledger':ledger})
    plot(summary,pd.DataFrame(coverage))
    report(summary,pair,ledger)
    write(OUT/'stage_decision.json',{'status':'DONE_FIXED_TABICL_LEARNING_CURVE','main_units':300,'predeclared_FULL_repeats':6,
        'independent_array_audit':'PASS_SAVED_ARRAYS_AND_SCOPE','learning_response_only':True,'promotion_decision':None,
        'confirmation_started':False,'new_model_family_or_adaptation':False,'TF_A0_prior_results_unchanged':True,'original_round16_full_scope_complete':False,
        'reported_at_unix':time.time()})


def plot(summary,coverage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    for phase,color in [('random','#0072B2'),('group','#D55E00')]:
        part=summary[summary.phase==phase].set_index('level').loc[LEVELS]
        for ax,name,label in zip(axes,['spearman','top10_recall','best10_regret'],['Spearman','Top 10% recall','Best-10 regret (lower is better)']):
            x=part.mean_n_train.to_numpy();y=part[name].to_numpy()
            ax.plot(x,y,'o-',label=phase,color=color);ax.fill_between(x,part[name+'_CI_low'],part[name+'_CI_high'],color=color,alpha=.13)
            ax.set_xlabel('Actual training rows (nested)');ax.set_ylabel(label);ax.grid(alpha=.2);ax.set_xscale('log',base=2)
    axes[0].legend();fig.suptitle('Fixed TabICLv2 + P12: existing-data learning response\n30 paired splits per task; descriptive 95% intervals')
    fig.savefig(OUT/'learning_curves.png',dpi=200);fig.savefig(OUT/'learning_curves.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for phase,color in [('random','#0072B2'),('group','#D55E00')]:
        part=coverage[coverage.phase==phase].groupby('level').mean(numeric_only=True).loc[LEVELS]
        axes[0].plot(part.n_train,part.test_fragment1_seen_fraction,'o-',label=phase,color=color)
        axes[1].plot(part.n_train,part.minimum_hamming_mean,'o-',label=phase,color=color)
    for ax,label in zip(axes,['Test first-fragment seen fraction','Mean nearest training Hamming distance']):
        ax.set_xscale('log',base=2);ax.set_xlabel('Actual training rows');ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/'coverage_response.png',dpi=200);fig.savefig(OUT/'coverage_response.svg');plt.close(fig)


def report(summary,paired,ledger):
    from datetime import datetime,timezone,timedelta
    p=read(CFG/'frozen_plan.json');report_path=ROOT/'docs/汇报/固定TabICL标签量与覆盖学习曲线报告_20261027.md';assert not report_path.exists()
    full=summary[summary.level=='FULL'];last=paired[(paired.from_level=='800')&(paired.to_level=='FULL')&(paired.metric=='spearman')]
    rows='\n'.join(f"| {r.phase} | {r.level} | {r.mean_n_train:.1f} ({r.min_n_train}–{r.max_n_train}) | {r.spearman:.6f} | {r.top10_recall:.6f} | {r.best10_regret:.6f} | {r.mae:.6f} | {r.rmse:.6f} |" for r in summary.itertuples())
    differences='\n'.join(f"| {r.phase} | {r.from_level}→{r.to_level} | {r.mean_delta_larger_minus_smaller:+.6f} | [{r.CI_95_low:+.6f}, {r.CI_95_high:+.6f}] | {r.wins}/{r.ties}/{r.losses} |" for r in paired[paired.metric=='spearman'].itertuples())
    resources={stage:read(OUT/(stage+'_resources.json')) for stage in ['main','repeat']}
    write(OUT/'complete_cost_and_resource_record.json',{'stages':resources,'runtime_setups':{stage:read(OUT/(stage+'_runtime.json')) for stage in resources},
        'total_elapsed_from_frozen_start_seconds':time.time()-p['task_started_unix'],'unit_cost_table':'cost_per_unit.csv',
        'parallel_times_not_summed_as_wall':True,'cold_process_E2E_measurement':None,'no_extra_deployment_timing_calls':True})
    random_delta=last[last.phase=='random'].iloc[0];group_delta=last[last.phase=='group'].iloc[0]
    text=f'''# 固定TabICLv2＋P12标签量与覆盖学习曲线

状态：**DONE_FIXED_TABICL_LEARNING_CURVE**。完成60份既有外层划分、五档嵌套训练量的300个主单元及6个预定FULL独立重复。随机任务800→FULL的平均配对Spearman变化为{random_delta.mean_delta_larger_minus_smaller:+.6f}，95%描述性区间[{random_delta.CI_95_low:+.6f}, {random_delta.CI_95_high:+.6f}]；分组任务为{group_delta.mean_delta_larger_minus_smaller:+.6f}，区间[{group_delta.CI_95_low:+.6f}, {group_delta.CI_95_high:+.6f}]。

## 固定身份与抽样

唯一数据为fad_latest_20261021的2004条149nt序列，独立gbsa、低分优先；P12为115–119及133–139的48列ACGU独热。固定TabICL2.2.0、源码c91f00df184a5097e584cb376f7e699e9f3444c4和通用v2回归权重。FP32、八视图、none/power、latin、outlier4、关闭AMP/FA3/TF32/KV缓存，batch_size1、safety_factor0.25，未调参、微调或搜索。

复用第十六轮30随机171001–171030和30第一片段分组173001–173030的精确索引。每个外训练仅按SeedSequence([202610271700, outer_seed])生成一次无标签排列，使用100/200/400/800/FULL前缀；没有依据标签或测试表现挑样。FULL采用该排列的完整顺序，与原T0顺序不同，因此300个主单元均重新计调用，未复用不同顺序的旧预测。分组FULL采用各折实际训练行数。

## 学习响应

| 任务 | 档位 | 实际训练行均值（范围） | Spearman | top10%召回 | best10 regret | MAE | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
{rows}

![学习曲线](../../reports/{OUT.name}/learning_curves.png)

阴影为按种子重采样的95%描述性区间。不同任务分别汇总，不把重复出现的序列当成独立样本。[完整曲线表](../../reports/{OUT.name}/learning_curve_summary.csv)。

相邻档差值为较大训练量减较小训练量，Spearman和召回正值有利，regret/MAE/RMSE负值有利。胜平负按各指标有利方向计数，平局阈值1e-12。bootstrap使用default_rng(202610271701)的20000次共同种子重采样，只估计已有数据内的学习响应，不作为晋级筛选。

| 任务 | 相邻档位 | 平均ΔSpearman | 95%描述性配对区间 | 胜/平/负 |
|---|---|---:|---|---|
{differences}

[五项指标全部配对结果](../../reports/{OUT.name}/adjacent_paired_results.csv)和[逐单元指标](../../reports/{OUT.name}/metrics_per_unit.csv)保留全部方向，不按测试结果选择某档模型。

## 片段覆盖与训练距离

![覆盖响应](../../reports/{OUT.name}/coverage_response.png)

[覆盖表](../../reports/{OUT.name}/coverage_per_unit.csv)记录实际训练行数、两个片段及组合唯一数、测试片段训练已见比例和最近12位点Hamming距离。第一片段分组任务始终保持测试第一片段未见。距离1、2、至少3和第一片段已见/未见分层见[全部分层结果](../../reports/{OUT.name}/distance_and_fragment_strata.csv)；层内少于20条时相关系数缺失，其余指标仅作描述。覆盖与标签量同时变化，这些分层不能解释为覆盖的单因素因果效应。

## 调用、成本和验收

实际上下文/预测各{ledger['contexts_completed']}次、逻辑视图{ledger['views_completed']}，没有额外预检或部署计时调用。全部尝试均计账；[调用账](../../reports/{OUT.name}/call_ledger.json)与[完整成本和资源记录](../../reports/{OUT.name}/complete_cost_and_resource_record.json)列明主矩阵、独立重复、模型加载、CPU、CUDA、完整GPU进程显存及RSS。单GPU串行执行，CPU辅助总数不超过2。

逐单元完整执行时间包含输入保存、当前上下文建立、八视图预测及结果记录，模型权重在同阶段驻留。启动与模型加载单列；独立流程的组件合计按每单元完整计入启动，明确标为保存实测组件之和，不能当作直接测得的冷进程端到端成本。没有增加新的端到端计时调用，缺少的冷进程计时保持为空。[逐单元成本](../../reports/{OUT.name}/cost_per_unit.csv)。两个串行阶段的进程CPU时间与墙钟分别记录，未混用并行时间。

独立数组复核核对全部精确输入、训练统计、候选ID、原始真值、五项指标及八视图均值；六个FULL重复在atol=rtol=1e-5内一致，训练统计与输入完全相同。见[保存数组验收](../../reports/{OUT.name}/independent_array_audit.json)、[重复明细](../../reports/{OUT.name}/independent_FULL_repeats.csv)。配置、日志、逐单元输入/预处理状态/预测及DONE由独立运行目录保存。

## 研究含义与边界

本批只检验固定TabICL在当前数据内对训练量和覆盖的响应。相邻档区间与方向用于描述哪里仍有收益、哪里证据尚不足；不能承诺达到0.60需要多少标签，也不能据此估计无重复性证据支持的性能上限。现有2004条样本未覆盖的片段和真实新序列不由本批验证。

本批不改变TF/A0既有负结果、TabICL研究强对照身份或第十六轮原全矩阵未完成状态；不启动100种子确认、生成算法、MD或新GBSA计算。完整机读决定见[阶段决定](../../reports/{OUT.name}/stage_decision.json)。
'''
    report_path.write_text(text,encoding='utf-8')
    write(OUT/'report_artifact.json',{'path':str(report_path.relative_to(ROOT)),'status':'DONE_FIXED_TABICL_LEARNING_CURVE'})


if __name__=='__main__':main()
