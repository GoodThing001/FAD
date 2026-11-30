"""Column-level paired summaries with seed resampling and simultaneous intervals."""
import io,json,sqlite3
import numpy as np
import pandas as pd
from .common import ROOT,OUT,write


def summarize(plan):
    rows=[];allcost=[]
    for folder in sorted((OUT/'background/seeds').iterdir()):
        audit=json.loads((folder/'array_audit.json').read_text(encoding='utf-8'));assert audit['status']=='PASS_SAVED_ARRAYS' and audit['units']==4995
        split=json.loads((folder/'split.json').read_text(encoding='utf-8'));db=sqlite3.connect(folder/'predictions.sqlite')
        for unit,kind,feature,state,blob,stored,cost,identifiable in db.execute('SELECT * FROM units'):
            rows.append({'seed':split['seed'],'phase':split['phase'],'unit':unit,'kind':kind,'feature':feature,'identifiable':bool(identifiable),**json.loads(stored)})
            allcost.append({'seed':split['seed'],'unit':unit,'state':state,**json.loads(cost)})
        db.close()
    frame=pd.DataFrame(rows);assert len(frame)==299700;frame.to_csv(OUT/'all_columns_per_seed.csv',index=False)
    pd.DataFrame(allcost).to_csv(OUT/'column_cost_per_seed.csv',index=False)
    rng=np.random.default_rng(202610273080);samples=rng.integers(0,30,(20000,30));summary=[]
    for phase in ['random','group']:
        part=frame[frame.phase==phase];ids=sorted(set(part.unit)-{'T0'});base=part[part.unit=='T0'].set_index('seed')
        gains=part.pivot(index='seed',columns='unit',values='spearman')[ids].sort_index().to_numpy()-base.spearman.sort_index().to_numpy()[:,None]
        identifiable=part.pivot(index='seed',columns='unit',values='identifiable')[ids].sort_index().to_numpy().all(axis=0)
        mean=gains.mean(0);se=gains.std(0,ddof=1)/np.sqrt(30);valid=identifiable&(se>1e-15)
        boot=np.empty((20000,len(ids)));maximum=np.zeros(20000)
        for start in range(0,20000,100):
            draw=gains[samples[start:start+100]].mean(1);boot[start:start+len(draw)]=draw
            if valid.any():maximum[start:start+len(draw)]=np.max(abs((draw[:,valid]-mean[valid])/se[valid]),axis=1)
        critical=float(np.quantile(maximum,.95));lower,upper=np.quantile(boot,[.025,.975],axis=0)
        for j,unit in enumerate(ids):
            values=part[part.unit==unit].set_index('seed').sort_index();delta=values.spearman-base.spearman.sort_index()
            usable=bool(identifiable[j]);row={'phase':phase,'unit':unit,'kind':values.kind.iloc[0],'feature':values.feature.iloc[0],'seeds':30,
                'identifiable_seeds':int(values.identifiable.sum()),'candidate_mean_spearman':float(values.spearman.mean()),'baseline_mean_spearman':float(base.spearman.mean()),
                'paired_mean_gain':float(mean[j]) if usable else None,'pointwise_CI_low':float(lower[j]) if usable else None,'pointwise_CI_high':float(upper[j]) if usable else None,
                'simultaneous_CI_low':float(mean[j]-critical*se[j]) if valid[j] else None,'simultaneous_CI_high':float(mean[j]+critical*se[j]) if valid[j] else None,
                'wins':int((delta>1e-12).sum()) if usable else None,'ties':int((abs(delta)<=1e-12).sum()) if usable else None,'losses':int((delta< -1e-12).sum()) if usable else None,
                'top10_recall_difference':float((values.top10_recall-base.top10_recall.sort_index()).mean()) if usable else None,
                'best10_regret_increase':float((values.best10_regret-base.best10_regret.sort_index()).mean()) if usable else None,
                'status':'DESCRIPTIVE_NO_STABLE_INTERVAL' if usable and not valid[j] else ('ESTIMABLE' if usable else 'NOT_IDENTIFIABLE_IN_ALL_SPLITS')}
            summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'paired_column_summary.csv',index=False)
    write(OUT/'stage_decision.json',{'status':'COMPLETE_AUDITED_COLUMN_SUBSET','outputs':299700,'random_seeds':30,'group_seeds':30,
      'scalar_features_tested':4946,'P_onehot_deletions_tested':48,'multiple_comparison':'95% max-absolute centered studentized bootstrap within each phase across4994 tests;20000 shared seed resamples',
      'unidentifiable_effects_are_missing_not_zero':True,'baseline_hardware':'same3080 execution as candidates','confirmation_started':False,'original_full_round_complete':False})
    report=ROOT/'docs/汇报/第十六轮3080逐数值列增量实验报告_20261027.md';report.parent.mkdir(parents=True,exist_ok=True);assert not report.exists()
    report.write_text('# 第十六轮3080逐数值列增量结果\n\n固定TabICLv2、原始独立gbsa目标和相同外层划分，完成4946个数值列追加、48个P12列删除与每种子T0对照，共299700份输出。30个随机及30个第一片段分组种子分别汇总，同序列多次出现不构成独立外部验证。\n\n[全部配对结果](../../reports/'+plan['tag']+'/paired_column_summary.csv)保留每列的正负结果、顶部发现及不可辨识项；[逐种子结果](../../reports/'+plan['tag']+'/all_columns_per_seed.csv)与[成本](../../reports/'+plan['tag']+'/column_cost_per_seed.csv)记录全部单位。各候选与同一3080上的固定T0配对，不混用5090基线。\n\n每个种子的保存数组审计核对候选、索引、原真值、八视图均值及五项指标；常数过滤后与P12完全相同的输入保留其列名与来源，并将不可辨识增量留空。列间同时区间用于描述有限目录内的证据，未授权自动确认或新模型筛选。\n\n本交付为逐列子集，不代表原始全背景删除及AF适配矩阵全部完成。\n',encoding='utf-8')
