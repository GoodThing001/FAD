"""Create the three-stage visual report from saved project results."""
from pathlib import Path
import json
import re
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
FIG=OUT/'brief_figures'
DATA=OUT/'brief_tables'
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
MAIN=OUT/'FMN新数据集启用后完整研究汇总_20261027.md'
TECH=OUT/'技术附录_全部16轮与完整数据_20261028.md'
if not TECH.exists():
    shutil.copyfile(MAIN,TECH)
    original=TECH.read_text(encoding='utf-8')
    TECH.write_text(original.replace('# FMN核糖开关新数据集启用后完整研究汇总',
                                    '# FMN核糖开关研究技术附录：全部16轮与完整数据',1),encoding='utf-8')

plt.rcParams.update({'font.sans-serif':['DejaVu Sans','Microsoft YaHei','SimHei'],
 'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
BLUE,ORANGE,GREEN,GRAY='#0072B2','#D55E00','#009E73','#777777'
RECORDS=[]
def load_json(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def csv(path):return pd.read_csv(ROOT/path)
def save(frame,name):frame.to_csv(DATA/(name+'.csv'),index=False,encoding='utf-8-sig')
def finish(fig,name,title,source):
    fig.tight_layout()
    for extension in ['png','svg']:fig.savefig(FIG/f'{name}.{extension}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    RECORDS.append({'figure':name,'title':title,'source':source})
def image(name,title):return f'![{title}](brief_figures/{name}.png)\n\n[下载矢量图SVG](brief_figures/{name}.svg)'

first=load_json('reports/feature_round2_20261024/existing_fusion_decision_metrics.json')
first_authority=load_json('reports/dataset_refresh_20261021/final_20261024/main_confirmation_and_motif.json')
rna=csv('reports/rnafm_round9_20261025/development_mean_metrics.csv')
tab10=csv('reports/tabicl_round10_20261025/execution/summary.csv')
arms=csv('reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv')
current=arms.groupby(['phase','unit'])[['spearman','top10_recall','best10_regret','mae','rmse']].mean()
rna_row=rna[(rna.phase=='random')&(rna.recipe_id=='P12_PT_ORDERED')].iloc[0]
rna_group=rna[(rna.phase=='motif')&(rna.recipe_id=='P12_PT_ORDERED')].iloc[0]
stages=pd.DataFrame([
 ['第一阶段\n新数据树模型融合',100,first_authority['rank_fusion_top3']['mean_spearman'],
  first['confirmation']['fusion']['top10_recall']['mean'],first['confirmation']['fusion']['best10_regret']['mean'],first['motif']['fusion']['spearman']['mean']],
 ['第二阶段\nRNA-FM冻结表示',30,rna_row.spearman,rna_row.top10_recall,rna_row.best10_regret,rna_group.spearman],
 ['第三阶段\n当前固定TabICLv2',30,current.loc[('random','T0'),'spearman'],current.loc[('random','T0'),'top10_recall'],current.loc[('random','T0'),'best10_regret'],current.loc[('group','T0'),'spearman']],
],columns=['stage','random_seeds','random_spearman','top10_recall','best10_regret','group_spearman'])
save(stages,'01_三个阶段代表结果')

fig,axes=plt.subplots(2,2,figsize=(12.5,8.3))
settings=[('random_spearman','A  Random-split Spearman ρ ↑',(.43,.55),4,False),
          ('top10_recall','B  Top-10% recall ↑',(.30,.43),1,True),
          ('best10_regret','C  Best-10 regret ↓',(0,4.8),2,False),
          ('group_spearman','D  Group-split Spearman ρ ↑',(.35,.50),4,False)]
for ax,(field,title,limits,digits,percent) in zip(axes.ravel(),settings):
    values=stages[field].to_numpy();ax.plot(range(3),values,'--',color=GRAY,lw=1.5)
    for index,(value,color) in enumerate(zip(values,[ORANGE,BLUE,GREEN])):
        ax.scatter(index,value,s=65,color=color,zorder=3)
        label=f'{value*100:.{digits}f}%' if percent else f'{value:.{digits}f}'
        ax.annotate(label,(index,value),xytext=(0,11),textcoords='offset points',ha='center',fontsize=11,fontweight='bold')
    ax.set_xticks(range(3),['Tree fusion','RNA-FM','TabICLv2'],fontsize=10);ax.set_ylim(*limits);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.15)
    ax.set_ylabel('GBSA score difference' if field=='best10_regret' else ('Recall (%)' if percent else 'Spearman ρ'))
    if percent:ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
fig.suptitle('Three-stage performance overview',fontsize=14)
finish(fig,'01_three_stage_metrics','三个阶段四项关键指标','第一轮确认与融合补充；第九轮RNA-FM汇总；第十六轮T0保存结果')

position=csv('docs/汇报/新数据集完整汇总_20261027/tables/23_25个变化坐标逐碱基计数.csv')
fig,axes=plt.subplots(1,2,figsize=(10.5,6.2))
for ax,label,total in zip(axes,['旧141 nt','新149 nt'],[2000,2004]):
    sub=position[position['数据集']==label];f=sub[['A计数','C计数','G计数','U计数']].to_numpy()/total
    im=ax.imshow(f,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set_yticks(range(len(sub)),[f"{r['坐标']} ({r['参考碱基']})" for _,r in sub.iterrows()]);ax.set_xticks(range(4),list('ACGU'))
    for y in range(len(sub)):
        for x in range(4):
            v=f[y,x];number=f'{v*100:.2f}%' if 0<v<.001 else f'{v*100:.1f}%'
            ax.text(x,y,number,ha='center',va='center',fontsize=8,color='white' if v>.55 else 'black')
    ax.set_title(f'{"Retired: 141 nt" if total==2000 else "Current: 149 nt"} (n = {total:,})',fontsize=11)
    ax.set_ylabel('Position (reference base)');ax.set_xlabel('Nucleotide')
fig.subplots_adjust(left=.09,right=.87,wspace=.35,top=.88,bottom=.08)
fig.colorbar(im,ax=axes,fraction=.025,pad=.02,label='Base frequency')
for extension in ['png','svg']:fig.savefig(FIG/f'02_base_frequency.{extension}',dpi=220,bbox_inches='tight')
plt.close(fig);RECORDS.append({'figure':'02_base_frequency','title':'参考碱基与样本频率','source':'旧2000条与新2004条逐位点计数'})

def box(ax,x,y,w,h,text,fc='#EAF3F8',fontsize=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',fc=fc,ec='#78909C'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,color='#566573',lw=1.1))
fig,ax=plt.subplots(figsize=(13,5.6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
for x,title,method,result,fc in [
 (.02,'I  Tree ensemble','Sequence features\nTree fitting → rank fusion','Task-specific fitting','#FFF0DF'),
 (.36,'II  RNA-FM','Frozen RNA encoder\nPCA → ridge regression','Representation transfer','#EAF3F8'),
 (.70,'III  TabICLv2','P12 encoding\nLabeled context → prediction','Tabular in-context learning','#EAF5E8')]:
    box(ax,x,.65,.28,.21,title,fc,12);box(ax,x,.28,.28,.26,method,fc,10);ax.text(x+.14,.13,result,ha='center',fontsize=10)
    arrow(ax,(x+.14,.65),(x+.14,.54))
arrow(ax,(.30,.76),(.36,.76));arrow(ax,(.64,.76),(.70,.76))
ax.set_title('Modeling strategies on the current dataset',fontsize=13)
finish(fig,'03_method_route','三阶段学习方式','已完成的树模型、RNA-FM与TabICL实验定义')

rna_names=['H_P12','P12_PT_ORDERED','P12_RND_ORDERED','B_FUSION']
rna_compare=rna[(rna.phase=='random')&rna.recipe_id.isin(rna_names)].set_index('recipe_id').loc[rna_names].reset_index()
save(rna_compare,'02_RNAFM同批关键对照')
fig,ax=plt.subplots(figsize=(10.8,4.3));vals=rna_compare.spearman.to_numpy();ax.plot(range(4),vals,'o-',color=BLUE,lw=1.6,ms=7)
labels=['P12\nRidge','P12 + RNA-FM\nRidge','P12 + random encoder\nRidge','Tree fusion']
ax.set_xticks(range(4),labels,fontsize=10);ax.set_ylim(.43,.53);ax.set_ylabel('Spearman ρ')
for i,v in enumerate(vals):ax.annotate(f'{v:.4f}',(i,v),xytext=(0,12),textcoords='offset points',ha='center',fontweight='bold')
ax.set_title('Frozen-encoder controls (n = 30 splits)',fontsize=13);ax.grid(axis='y',alpha=.15)
finish(fig,'04_rnafm_controls','RNA-FM与同头、随机编码器、树模型比较','reports/rnafm_round9_20261025/development_mean_metrics.csv')

tab_compare=tab10[(tab10.phase=='random')&tab10.recipe_id.isin(['B_XGB','B_FUSION','T_TABICL_P12'])].set_index('recipe_id').loc[['B_XGB','B_FUSION','T_TABICL_P12']].reset_index()
save(tab_compare,'03_TabICL同批关键对照')
fig,ax=plt.subplots(figsize=(9,4.2));v=tab_compare.spearman.to_numpy();ax.plot(range(3),v,'o-',color=GREEN,ms=8)
ax.set_xticks(range(3),['XGBoost','Tree fusion','TabICLv2']);ax.set_ylim(.46,.54);ax.set_ylabel('Spearman ρ');ax.grid(axis='y',alpha=.15)
for i,value in enumerate(v):ax.annotate(f'{value:.4f}',(i,value),xytext=(0,11),textcoords='offset points',ha='center',fontweight='bold')
ax.annotate('Δρ = +0.0100\nWins: 27/30',xy=(2,v[2]),xytext=(.85,.524),arrowprops={'arrowstyle':'->','color':GRAY},fontsize=10)
ax.set_title('Paired model comparison (n = 30 splits)',fontsize=13)
finish(fig,'05_tabicl_same_splits','TabICL同一拆分比较','reports/tabicl_round10_20261025/execution/summary.csv; paired_results.csv')

fig,axes=plt.subplots(1,2,figsize=(11.5,4.1))
for ax,phase,title in zip(axes,['random','group'],['Random split','Group split']):
    data=current.loc[phase].loc[['T0','TF','A0'],'spearman'];ax.plot(range(3),data,'o-',color=BLUE,ms=7)
    ax.set_xticks(range(3),['T0: fixed','TF: selection','A0: fine-tuning'],fontsize=10);ax.set_ylim(.35,.55);ax.set_title(title);ax.set_ylabel('Spearman ρ');ax.grid(axis='y',alpha=.15)
    for i,value in enumerate(data):ax.annotate(f'{value:.4f}',(i,value),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
fig.suptitle('TabICLv2 adaptation comparison (n = 30 splits per task)',fontsize=12)
finish(fig,'06_current_adjustments','当前固定模型、选组与微调','reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv')

learning=csv('reports/tabicl_label_coverage_20261027/learning_curve_summary.csv')
save(learning,'04_固定特征增加训练样本')
fig,ax=plt.subplots(figsize=(9.5,4.3))
for phase,color,label in [('random',GREEN,'Random split'),('group',ORANGE,'Group split')]:
    sub=learning[learning.phase==phase].set_index('level').loc[['100','200','400','800','FULL']]
    ax.plot(range(5),sub.spearman,'o-',color=color,label=label,ms=6)
    for i,value in enumerate(sub.spearman):ax.annotate(f'{value:.3f}',(i,value),xytext=(0,8 if phase=='random' else -15),textcoords='offset points',ha='center',fontsize=9)
ax.set_xticks(range(5),['100','200','400','800','Full']);ax.set_ylim(.24,.56);ax.set_ylabel('Spearman ρ');ax.set_xlabel('Training sample size');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);ax.set_title('Label-efficiency curve (48 fixed features)',fontsize=13)
finish(fig,'07_more_labels','训练样本量与TabICL排序','reports/tabicl_label_coverage_20261027/learning_curve_summary.csv')

ranking=pd.DataFrame([['MLP\nMSE',.441619],['MLP\nRankNet',.455765],['TabICLv2',.510586]],columns=['method','spearman'])
save(ranking,'05_RankNet含义与结果')
fig,ax=plt.subplots(figsize=(9.5,4));ax.plot(range(3),ranking.spearman,'o-',color=BLUE,ms=7);ax.set_xticks(range(3),ranking.method);ax.set_ylim(.40,.55);ax.set_ylabel('Spearman ρ');ax.set_title('Ranking-loss comparison',fontsize=12);ax.grid(axis='y',alpha=.15)
for i,value in enumerate(ranking.spearman):ax.annotate(f'{value:.4f}',(i,value),xytext=(0,11),textcoords='offset points',ha='center',fontweight='bold')
finish(fig,'08_ranknet','匹配MLP中的RankNet','第十四轮P12排序目标适配实验报告')

fig,axes=plt.subplots(1,2,figsize=(12,4.2))
for ax,title,train,test in [
 (axes[0],'Random split','A₁  A₂  B₁  B₂  C₁','A₃  B₃  C₂'),
 (axes[1],'Group split','A₁  A₂  B₁  B₂','C₁  C₂  C₃')]:
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off');ax.set_title(title,fontsize=13)
    box(ax,.05,.56,.90,.21,'Train: '+train,'#EAF3F8',12)
    box(ax,.05,.19,.90,.21,'Test: '+test,'#FFF0DF',12)
    ax.text(.5,.045,'A / B / C: first-fragment groups',ha='center',fontsize=10,color=GRAY)
finish(fig,'09_split_design','随机划分与第一片段分组划分示意','schematic; saved split definitions, not sample counts')

fig,ax=plt.subplots(figsize=(12,4.5));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
for x,text,fc in [(.02,'Surrogate\n& selection','#EAF3F8'),(.36,'MMGBSA\ncalculation','#FFF0DF'),(.70,'Label QC\n& feedback','#EAF5E8')]:
    box(ax,x,.50,.27,.28,text,fc,12)
arrow(ax,(.29,.64),(.36,.64));arrow(ax,(.63,.64),(.70,.64))
ax.add_patch(FancyArrowPatch((.835,.49),(.155,.49),connectionstyle='arc3,rad=-.38',arrowstyle='-|>',mutation_scale=14,color=GRAY,lw=1.3))
ax.text(.495,.18,'Refit after each completed batch',ha='center',fontsize=11)
ax.text(.495,.91,'Prospective MMGBSA feedback loop',ha='center',fontsize=14)
finish(fig,'10_feedback_loop','同流程MMGBSA主动学习协作闭环','prospective workflow, no new candidate evaluation performed')

replay6=csv('reports/surrogate_round6_20261024/confirmation_discovery_curve.csv')
replay7=csv('reports/surrogate_round7_20261024/development_discovery_curve.csv')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for strategy,label,color in [('random','Random',GRAY),('greedy','Dynamic greedy',GREEN)]:
    d=replay6[replay6.strategy==strategy].sort_values('batch');axes[0].plot(d.batch*20,d.regret,'o-',label=label,color=color)
for arm,label,color in [('A_random','Random',GRAY),('B_xgb_dynamic','Dynamic greedy',GREEN),('C_xgb_static','Static ranking',ORANGE)]:
    d=replay7[replay7.arm==arm].sort_values('batch');axes[1].plot(d.batch*20,d.mean_discovery_regret,'o-',label=label,color=color)
for ax,title in zip(axes,['Round 6: confirmation (n = 100)','Round 7: feedback (n = 30)']):
    ax.set_title(title,fontsize=12);ax.set_xlabel('Newly queried labels');ax.set_ylabel('Discovery regret ↓');ax.set_xticks([20,40,60,80,100]);ax.set_ylim(0,10);ax.grid(axis='y',alpha=.15);ax.legend(frameon=False,fontsize=9)
finish(fig,'11_pool_replay','新数据上已完成的有限池发现与反馈重训','round6 confirmation_discovery_curve.csv; round7 development_discovery_curve.csv')
save(replay6,'07_有限池确认曲线');save(replay7,'08_反馈重训开发曲线')

CI=first_authority['rank_fusion_top3']['mean_ci95']
doc=(OUT/'brief_report_template.md').read_text(encoding='utf-8')
figure_map={
 '01':('01_three_stage_metrics','图1　三阶段关键指标'),
 '02':('02_base_frequency','图2　设计位点碱基频率'),
 '09':('09_split_design','图3　评价划分示意'),
 '03':('03_method_route','图4　三阶段学习机制'),
 '04':('04_rnafm_controls','图5　RNA-FM冻结表示对照'),
 '05':('05_tabicl_same_splits','图6　同划分模型比较'),
 '06':('06_current_adjustments','图7　TabICL适配对照'),
 '07':('07_more_labels','图8　固定特征标签量曲线'),
 '08':('08_ranknet','图9　排序目标对照'),
 '10':('10_feedback_loop','图10　MMGBSA反馈协作流程'),
 '11':('11_pool_replay','图11　已完成的有限池回放')}
for code,(filename,title) in figure_map.items():
    doc=doc.replace('{{FIG'+code+'}}',image(filename,title))
MAIN.write_text(doc,encoding='utf-8')
pd.DataFrame(RECORDS).to_csv(DATA/'06_图表数据来源.csv',index=False,encoding='utf-8-sig')

mermaid='''\n\n## 三阶段汇报图的结构源\n\n```mermaid
flowchart LR
    accTitle: Three stages on the current RNA dataset
    accDescr: All stages use the current 149nt dataset. Tree baselines precede frozen RNA-FM representation evaluation and fixed TabICLv2 modeling. They are research stages, not a guaranteed monotonic gain.
    tree_models["新数据树模型融合"] --> frozen_rnafm["RNA-FM冻结表示探索"]
    frozen_rnafm --> fixed_tabicl["固定TabICLv2＋P12"]
```
'''
technical=TECH.read_text(encoding='utf-8')
if '## 三阶段汇报图的结构源' not in technical:TECH.write_text(technical+mermaid,encoding='utf-8')
print(json.dumps({'main_characters':len(doc),'figures':len(RECORDS),'tables':2,'stage_means':stages[['random_spearman','top10_recall','best10_regret','group_spearman']].to_dict('records')},ensure_ascii=False))
