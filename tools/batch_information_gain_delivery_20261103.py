"""Recover the bounded information-gain comparison and independently verify endpoints."""
import csv
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.stats import rankdata,pearsonr

ROOT=Path(__file__).resolve().parents[1]
TAG='batch_information_gain_20261103'
EVIDENCE=ROOT/'evidence'/TAG
RECOVERED=EVIDENCE/'recovered'
OUT=ROOT/'reports'/TAG


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def write(path,value):
    with path.open('x',encoding='utf-8') as h:json.dump(value,h,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    started,cpu=time.time(),time.process_time()
    source=RECOVERED/'reports'/TAG
    assert read(RECOVERED/'runs'/TAG/'DONE')['acceptance_ok']
    assert read(source/'execution_complete.json')['replay_return_code']==0
    assert read(source/'replay_independent_audit.json')['status']=='PASS'
    inventory=read(EVIDENCE/'inventory.json')
    assert all((RECOVERED/f['path']).stat().st_size==f['bytes'] for f in inventory['files'])
    for file in source.rglob('*'):
        if not file.is_file():continue
        relative=file.relative_to(source);target=OUT/relative
        if target.exists():
            if relative.as_posix()=='CPU_RULE_TESTS_PASS.json':target=OUT/'remote_CPU_RULE_TESTS_PASS.json'
            else:
                assert target.read_bytes()==file.read_bytes(),str(relative);continue
        assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,target)
    for name in [TAG,TAG+'_CPU_remote',TAG+'_candidates']:
        if (RECOVERED/'runs'/name).exists():
            assert not (ROOT/'runs'/name).exists();shutil.copytree(RECOVERED/'runs'/name,ROOT/'runs'/name)
    for relative,stored in read(OUT/'preserved_inputs/files.json').items():
        assert (ROOT/relative).read_bytes()==(OUT/'preserved_inputs'/stored).read_bytes(),relative
    with (OUT/'metrics.csv').open(encoding='utf-8-sig',newline='') as h:records=list(csv.DictReader(h))
    lookup={(r['stage'],r['phase'],int(r['seed']),r['method']):r for r in records}
    recomputed={}
    for key,r in lookup.items():
        stage,phase,seed,method=key;folder=OUT/stage/phase/str(seed)
        file=folder/'initial_evaluation.npz' if method=='initial' else folder/method/'evaluation.npz'
        with np.load(file) as z:
            residual=z['truth']-z['prediction']
            values={'spearman':float(pearsonr(rankdata(z['truth']),rankdata(z['prediction'])).statistic),
                    'mae':float(np.mean(abs(residual))),'rmse':float(np.sqrt(np.mean(residual**2)))}
        assert all(abs(values[m]-float(r[m]))<1e-12 for m in values)
        recomputed[key]=values
    dev=read(OUT/'development_decision.json');decision=read(OUT/'decision.json');winner=dev['winner']
    decisions={'development':dev}
    if winner:decisions['confirmation']=read(OUT/'confirmation_decision.json')
    checked_intervals=0
    for stage,entry in decisions.items():
        for phase,stream in [('group',10),('random',20)]:
            seeds=sorted({s for st,p,s,m in lookup if st==stage and p==phase})
            bseed=int(np.random.SeedSequence([20261104,20261103,stream]).generate_state(1)[0])
            draw=np.random.default_rng(bseed).integers(0,len(seeds),(10000,len(seeds)))
            for method,metrics in entry['phases'][phase]['comparisons'].items():
                for metric in ['spearman','mae','rmse']:
                    difference=np.array([recomputed[stage,phase,s,method][metric]-recomputed[stage,phase,s,'v2_R'][metric] for s in seeds])
                    baseline=np.array([recomputed[stage,phase,s,'v2_R'][metric] for s in seeds])
                    for name,values in [(metric,difference)]+([] if metric=='spearman' else [(metric+'_relative',difference/baseline)]):
                        ci=np.quantile(values[draw].mean(1),[.025,.975]);reported=metrics[name]
                        assert abs(reported['mean']-values.mean())<1e-12 and np.allclose(ci,reported['CI95'],atol=1e-12,rtol=0)
                        oriented=values if metric=='spearman' else -values
                        assert reported['better']==int((oriented>1e-12).sum()) and reported['worse']==int((oriented< -1e-12).sum())
                        checked_intervals+=1
    eligible=[m for m in ['IVR','LCMD'] if dev['phases']['group']['comparisons'][m]['spearman']['mean']>0 and dev['phases']['random']['comparisons'][m]['spearman']['mean']>=-.005]
    selected=max(eligible,key=lambda m:dev['phases']['group']['comparisons'][m]['spearman']['mean']) if eligible else None
    assert selected==winner
    promote=False
    if winner:
        g,r=[decision['phases'][p]['comparisons'][winner]['spearman'] for p in ['group','random']]
        promote=g['mean']>=.005 and g['CI95'][0]>0 and r['CI95'][0]>=-.005 and all(decision['phases'][p]['comparisons'][winner][m+'_relative']['CI95'][1]<=.01 for p in ['group','random'] for m in ['mae','rmse'])
    assert decision['promote']==promote
    costs=read(OUT/'process_costs.json');ledger=read(OUT/'call_ledger.json');plan=read(ROOT/'configs/experiments'/TAG/'frozen_plan.json')
    assert ledger==costs['ledger'] and all(ledger[k]<=v for k,v in plan['limits'].items())
    assert ledger['model_loads_attempted']==ledger['model_loads_completed']==1
    assert ledger['contexts_attempted']==ledger['contexts_completed']==len(records)+int(promote)
    assert ledger['predicts_attempted']==ledger['predicts_completed'] and ledger['views_charged']==ledger['views_completed']==8*ledger['predicts_attempted']
    assert read(OUT/'replay_weight_no_update.json')['parameter_versions_unchanged']
    suggested=ROOT/'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv'
    if promote:
        assert read(OUT/'candidate_independent_audit.json')['status']=='PASS'
        assert read(ROOT/'runs'/ (TAG+'_candidates')/'PARKED')['acceptance_ok']
        suggested=ROOT/'data/latest_20261021/pending_candidates_1000_information_gain_20261103.csv'
        assert not suggested.exists();shutil.copyfile(OUT/'main/candidates_1000.csv',suggested)
    receipt={'status':'COMPLETE_AUDITED_INFORMATION_GAIN_COMPARISON','development_winner':winner,'promote':promote,
             'suggested_csv':str(suggested),'evaluations_recomputed':len(records),'paired_intervals_recomputed':checked_intervals,
             'v2_and_R100_unchanged':True,'model_calls_added_by_delivery':0,'measurement_submissions':0,'real_label_intakes':0,'R_reveals':0,
             'real_batch_state':'PENDING_PROTOCOL/PARKED','local_CPU_seconds':time.process_time()-cpu,'local_wall_seconds':time.time()-started,
             'finished_unix':time.time(),'task_elapsed_seconds':time.time()-plan['created_unix'],
             'within_24h':time.time()-plan['created_unix']<=plan['task_calendar_seconds'],
             'monetary_cost':None,'whole_task_CPU_seconds':None}
    write(OUT/'delivery_receipt.json',receipt)
    source_costs={'model_process':costs,'remote_CPU_tests':read(OUT/'remote_CPU_RULE_TESTS_PASS.json'),
                  'local_CPU_attempts':read(EVIDENCE/'local_CPU_attempts.json'),
                  'CPU_preflight_audit':read(EVIDENCE/'CPU_preflight_audit.json'),
                  'replay_audit_included_in_model_process':read(OUT/'replay_independent_audit.json'),
                  'remote_packaging':{k:inventory[k] for k in ['packaging_CPU_seconds','packaging_wall_seconds']},
                  'local_recovery':read(EVIDENCE/'recovery.json'),'local_delivery':receipt,
                  'sum_policy':'Do not add nested model, selection and audit timings twice; unknown CPU and money remain null.'}
    write(OUT/'cost_scope.json',source_costs)
    lines=['# 条件方差削减、LCMD与v2预测增益比较','',
           ('确认阶段通过晋级门槛，另存新版1000条候选。' if promote else '未取得符合冻结晋级门槛的预测增益，保留v2待测名单。'),'',
           '每组初始400条标签，各方法一次新增900条真实历史标签，固定TabICLv2＋48列P12、FP32、8视图原生均值。开发阶段每类划分30种子，确认阶段仅检验开发胜出方法，每类100种子。贪心为固定对照。所有批次在读取U/H真值前冻结。', '',
           '## 预测结果','']
    for stage,entry in decisions.items():
        lines += [('开发阶段' if stage=='development' else '确认阶段')+'：','',
                  '|划分|方法|更新后Spearman|相对初始增量|相对v2差值|配对95%区间|MAE|RMSE|',
                  '|---|---|---:|---:|---:|---|---:|---:|']
        for phase,label in [('group','A背景隔离'),('random','随机')]:
            p=entry['phases'][phase]
            for method,m in p['means'].items():
                if method=='initial':continue
                delta=p['comparisons'].get(method,{}).get('spearman')
                effect=f"{delta['mean']:+.6f}" if delta else '0'
                ci=f"[{delta['CI95'][0]:+.6f}, {delta['CI95'][1]:+.6f}]" if delta else '基线'
                lines.append(f"|{label}|{method}|{m['spearman']:.6f}|{m['learning_increment']:+.6f}|{effect}|{ci}|{m['mae']:.6f}|{m['rmse']:.6f}|")
        lines.append('')
    lines += ['学习增量为更新后保留集Spearman减同组初始值；选样增益为新方法减v2。误差指标越低越好，better/worse均按各自指标方向计数。', '',
              '## 选样实现与解释范围','',
              '两个方法共享256维Nyström表示，核为等权的Hamming相似性和初始TabICL预测响应相似性。响应尺度仅使用L标签标准差；以L条件化后，IVR最大化参考集平均条件方差削减，LCMD选择距离平方和最大的簇中的最远候选。它们是固定的核适配方案，条件方差不等同于校准后的TabICL不确定性，也不等同于论文原生梯度核复现。', '',
              '回放参考域只使用U，不提供H序列或标签给选样器。400→1300的历史数据回放不能直接换算为真实2004→2904增益。新种子复用同一2004条历史数据，配对区间描述该数据集的划分随机性；新空间仍需未来真实标签与隔离R100验证。', '',
              '## 晋级与交付','',
              f'开发胜出方法：{winner}。晋级结果：{promote}。', '',
              '晋级需背景隔离Spearman差值均值≥0.005且95%区间下界>0；随机划分差值区间下界≥−0.005；两类划分MAE/RMSE相对增幅区间上界≤1%。参数与门槛在模型调用前冻结。', '',
              f'建议名单：`{suggested}`。原v2、VNS与R100记录保持不变，真实批次为PENDING_PROTOCOL/PARKED。测量提交、真实新标签接收、R揭示均为0。', '',
              '## 审计与成本','',
              f"本地重算{len(records)}份评价、{checked_intervals}个配对区间，与服务器记录一致。独立选择审计逐步核对LCMD全部选择、IVR每步方差削减，并在每100步及末步独立核对全候选最优值。所有原候选保护文件逐字节一致。", '',
              f"模型加载{ledger['model_loads_attempted']}次，上下文{ledger['contexts_attempted']}次，预测{ledger['predicts_attempted']}次，计费视图{ledger['views_charged']}个；实验进程墙钟{costs['wall_seconds']:.3f}秒，CPU {costs['CPU_seconds']:.3f}秒。模型预测失败{ledger['predicts_attempted']-ledger['predicts_completed']}次。", '',
              '成本分项见cost_scope.json，模型进程内的选样与审计时间不重复累加；未完整计量的整项CPU与货币费用保留null。原始指标metrics.csv、阶段决策、每组选择轨迹及预测、replay_independent_audit.json、delivery_receipt.json均保留。', '',
              '方法依据：[回归批量主动学习框架](https://jmlr.org/papers/v24/22-0937.html)。']
    (OUT/'预测增益比较与交付结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
