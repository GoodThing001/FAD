"""Freeze winners on development only; verify predictions and summarize paired evidence."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,rankdata
ROOT=Path(__file__).resolve().parents[1]
PREFIX='refresh20261021_'
KEY=['model','features','selector','target']
def load(name):
    p=ROOT/'runs'/(PREFIX+name)
    assert (p/'DONE').exists(),f'{name} is incomplete'
    return pd.read_csv(p/'metrics.csv')
def ci(v):
    v=np.asarray(v);rng=np.random.default_rng(21021)
    samples=rng.choice(v,(10000,len(v)),replace=True).mean(axis=1)
    return [float(np.quantile(samples,.025)),float(np.quantile(samples,.975))]
def freeze():
    dev=pd.concat([load(k) for k in ['sequence','structure','selection']],ignore_index=True).drop_duplicates(['seed']+KEY)
    means=dev.groupby(KEY,as_index=False).agg(spearman=('spearman','mean'),n=('seed','nunique'))
    assert (means.n==30).all()
    means=means.sort_values(['spearman']+KEY,ascending=[False,True,True,True,True]);p=ROOT/'reports';p.mkdir(exist_ok=True)
    recipes=means.head(3)[KEY].to_dict('records')
    for baseline in [{'model':'RF','features':'P','selector':'all','target':'raw'},{'model':'XGB','features':'P','selector':'all','target':'raw'}]:
        if baseline not in recipes:recipes.append(baseline)
    (p/'frozen_recipes.json').write_text(json.dumps({'recipes':recipes,'selection_rule':'Top three development mean Spearman; add fixed RF/P and XGB/P baselines; no confirmation outcomes used','development_rows':len(dev)},indent=2))
    means.to_csv(p/'development_leaderboard.csv',index=False)
    template=json.loads((ROOT/'configs/experiments/refresh_20261021/sequence.json').read_text())
    for phase,seeds,start in [('confirmation',100,22001),('motif',30,23001)]:
        c=json.loads(json.dumps(template));c['name']='refresh_'+phase;c['arguments'].update({'phase':phase,'features':'data/features/refresh_20261021/nupack.csv','recipes':'reports/frozen_recipes.json','seeds':seeds,'seed-start':start});c['acceptance']['expected_rows']=len(recipes)*seeds
        (ROOT/f'configs/experiments/refresh_20261021/{phase}.json').write_text(json.dumps(c,indent=2))

def report():
    report=ROOT/'reports';frames=[];validation=[]
    df=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv')
    for name in ['sequence','structure','selection','gpu_sequence','gpu_structure','confirmation','motif','dock']:
        metrics=load(name);run=ROOT/'runs'/(PREFIX+name)
        assert json.loads((run/'run_manifest.json').read_text())['canonical_data']['registry_match']
        for r in metrics.to_dict('records'):
            path=run/'checkpoints'/('' if name.startswith('gpu') else 'cells')/r['prediction_file']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['prediction_sha256']
            pred=pd.read_csv(path);idx=pred.canonical_index.to_numpy(int)
            assert len(set(idx))==len(idx) and np.allclose(pred.truth,df.gbsa.iloc[idx],rtol=1e-12,atol=1e-12)
            split=json.loads((run/'checkpoints'/f'split_{r["seed"]}.json').read_text())
            assert not set(split['train'])&set(idx) and set(split['test'])==set(idx)
            sp=0. if np.std(pred.prediction)==0 else float(pearsonr(rankdata(pred.truth),rankdata(pred.prediction))[0])
            assert abs(sp-r['spearman'])<1e-10
        validation.append({'stage':name,'verified_prediction_files':len(metrics),'status':'pass'})
        metrics['stage']=name;frames.append(metrics)
    allm=pd.concat(frames,ignore_index=True)
    allm.to_csv(report/'all_metrics.csv',index=False)
    result=[]
    for key,g in allm.groupby(['stage']+KEY):
        result.append(dict(zip(['stage']+KEY,key),n_seeds=len(g),mean_spearman=float(g.spearman.mean()),ci95=ci(g.spearman),mean_mae=float(g.mae.mean()),mean_top10_recall=float(g.top10_recall.mean()),mean_best10_regret=float(g.best10_regret.mean())))
    (report/'summary.json').write_text(json.dumps(result,indent=2))
    confirm=load('confirmation');paired=[];base=confirm[(confirm.model=='RF')&(confirm.features=='P')&(confirm.selector=='all')&(confirm.target=='raw')].set_index('seed').spearman
    for key,g in confirm.groupby(KEY):
        delta=g.set_index('seed').spearman-base;assert len(delta)==100 and delta.notna().all()
        paired.append(dict(zip(KEY,key),mean_delta=float(delta.mean()),median_delta=float(delta.median()),ci95=ci(delta),wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum())))
    # Uniform rank fusion uses the top three frozen development recipes, never per-seed winners.
    recipes=json.loads((report/'frozen_recipes.json').read_text())['recipes'][:3];fusion=[]
    for seed in sorted(confirm.seed.unique()):
        predictions=[];truth=None
        for recipe in recipes:
            rows=confirm[confirm.seed==seed]
            for k,v in recipe.items():rows=rows[rows[k]==v]
            assert len(rows)==1
            f=ROOT/'runs'/(PREFIX+'confirmation')/'checkpoints/cells'/rows.iloc[0].prediction_file
            pp=pd.read_csv(f).sort_values('canonical_index')
            if truth is None:truth=pp.truth.to_numpy();index=pp.canonical_index.to_numpy()
            else:assert np.array_equal(index,pp.canonical_index.to_numpy())
            predictions.append(rankdata(pp.prediction)/len(pp))
        v=float(pearsonr(rankdata(truth),rankdata(np.mean(predictions,axis=0)))[0]);fusion.append({'seed':int(seed),'spearman':v})
    pd.DataFrame(fusion).to_csv(report/'confirmation_rank_fusion.csv',index=False)
    fd=np.array([r['spearman']-base.loc[r['seed']] for r in fusion]);paired.append({'model':'uniform_rank_fusion_top3','mean_spearman':float(np.mean([r['spearman'] for r in fusion])),'mean_delta':float(fd.mean()),'ci95':ci(fd),'wins':int((fd>1e-12).sum()),'ties':int((abs(fd)<=1e-12).sum()),'losses':int((fd< -1e-12).sum())})
    (report/'paired_confirmation.json').write_text(json.dumps(paired,indent=2));(report/'prediction_audit.json').write_text(json.dumps(validation,indent=2))
    aux=load('dock');auxiliary=[]
    for key in ['P','PKWEN']:
        baseline=aux[aux.features==key+'_gbsa_only'].set_index('seed').spearman
        for arm in ['observed_dock','predicted_dock']:
            diff=aux[aux.features==key+'_'+arm].set_index('seed').spearman-baseline
            assert len(diff)==30 and diff.notna().all()
            auxiliary.append({'features':key,'arm':arm,'mean_delta':float(diff.mean()),'ci95':ci(diff),'wins':int((diff>1e-12).sum()),'ties':int((abs(diff)<=1e-12).sum()),'losses':int((diff< -1e-12).sum())})
    (report/'paired_dock_availability.json').write_text(json.dumps(auxiliary,indent=2))
    best=sorted([r for r in result if r['stage']=='confirmation'],key=lambda r:-r['mean_spearman'])[0]
    text=['# 新数据集方法与特征重新评估','',f'数据：2004条149nt RNA。目标仅为新表 MMGBSA → gbsa。旧数据、旧特征缓存和旧性能结论均已退役。',
          '',f'确认组最佳固定配方：{best["model"]} / {best["features"]} / {best["selector"]} / {best["target"]}，100种子平均Spearman {best["mean_spearman"]:.5f}，种子均值bootstrap 95%区间 {best["ci95"]}。',
          '', '## 实验范围与解释', '', 'P：149位点one-hot；K：1–3mer频率；W：12个变化位点的局部二核苷酸窗口；E：12位点的两两16类别交互；N：新序列NUPACK能量、配对概率、熵、距离。31种非空组合全部重新评价。',
          '', '八种经典方法：Ridge、SVR、RF、ExtraTrees、GBR、XGBoost、LightGBM、CatBoost；MLP五成员集成及CNN五成员集成为单独30种子GPU诊断。特征选择all/Spearman/MI/ET、raw/rank/训练折winsor在ET/XGB/SVR上交叉比较。',
          '', '开发种子21001–21030；开发后冻结三配方及两个位置基线，确认22001–22100；片段115–119分组外推23001–23030。每种子所有配置共用划分。特征筛选、归一化、目标变换仅使用训练折。',
          '', '## 边界', '', 'NUPACK暂按历史默认30℃，待用户确认；没有149nt WT，未编造WT、突变角色、WT结构差值或旧Pre/Aft/Gap2。Docking Score未进入主线输入。单独30种子XGB支线比较GBSA-only、三折OOF预测dock、真实观测dock；真实dock需在候选时另算，只是可用性上界，不混入主线优选。没有新增真实MD/GBSA计算。',
          '', '重复随机划分和种子bootstrap衡量本数据上的划分敏感性，区间不等同独立外部验证。开发大量配置存在选择偏差；冻结的100种子确认缓解分割偶然性，但仍共享同一批序列。外推分组仅覆盖一个设计片段。',
          '', '旧论文预训练配方、完整主动学习和七种生成搜索尚未在新骨架复现；本报告不把新神经基线称为原论文完整复现。生成搜索仍缺实际WT/约束，真实候选闭环仍需实验协议。',
          '', '## 证据', '', '完整配置、数据哈希、环境、日志、逐种子预测、训练折选中特征和DONE标记在服务器runs；汇总all_metrics.csv、summary.json、paired_confirmation.json、prediction_audit.json及frozen_recipes.json与报告同目录。']
    (report/'新数据集重新评估报告_20261021.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps({'audited_prediction_files':sum(v['verified_prediction_files'] for v in validation),'best':best},indent=2))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='report':report()
    else:raise ValueError(sys.argv[1])
