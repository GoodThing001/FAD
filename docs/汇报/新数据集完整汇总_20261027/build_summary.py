"""Build the current-dataset research report from saved reports and metrics."""
from pathlib import Path
import json
import re
import shutil
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
DATA = OUT / 'tables'
for folder in (FIG, DATA):
    folder.mkdir(exist_ok=True)
R16 = ROOT / 'reports/rna_round16_24h_r1_20261027'
SOURCES = []

def read(path):
    return (ROOT / path).read_text(encoding='utf-8-sig')

def js(path):
    return json.loads(read(path))

def csv(path):
    return pd.read_csv(ROOT / path)

def link(path, label=None):
    path = Path(path)
    absolute = path if path.is_absolute() else ROOT / path
    relative = Path(__import__('os').path.relpath(absolute, OUT)).as_posix()
    return f'[{label or path.name}]({relative})'

def source(path, role):
    SOURCES.append({'path':str(path), 'role':role})
    return link(path)

def fmt(value):
    if pd.isna(value):
        return '—'
    if isinstance(value, (float, np.floating)):
        return f'{value:.6f}'
    if isinstance(value, (int, np.integer)):
        return str(value)
    return str(value).replace('|', '\\|').replace('\n', ' ')

def table(frame):
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(lines)

def save_table(frame, name):
    frame.to_csv(DATA / f'{name}.csv', index=False, encoding='utf-8-sig')

def extract_tables(path):
    lines = read(path).splitlines()
    result, heading = [], ''
    index = 0
    while index < len(lines):
        if lines[index].startswith('#'):
            heading = lines[index].lstrip('#').strip()
        if lines[index].lstrip().startswith('|'):
            block = []
            while index < len(lines) and lines[index].lstrip().startswith('|'):
                block.append(lines[index]); index += 1
            if len(block) >= 2 and re.search(r'\|\s*:?-', block[1]):
                result.append((heading, '\n'.join(block)))
        else:
            index += 1
    return result

REPORT_NAMES = [
 '新数据集重跑最终报告_20261024.md',
 '第二轮特征表示与条件收益实验报告_20261024.md',
 '第三轮组级特征选择与融合实验报告_20261024.md',
 '第四轮固定P12的XGB代理优化实验报告_20261024.md',
 '第五轮固定P12损失与顶部发现实验报告_20261024.md',
 '第六轮低标签学习曲线与有限池回放实验报告_20261024.md',
 '第七轮反馈重训价值与低标签代理选择实验报告_20261024.md',
 '第八轮交互模型与片段核代理实验报告_20261025.md',
 '第九轮冻结RNA预训练表示与条件收益实验报告_20261025.md',
 '第十轮TabICLv2回归实验报告_20261025.md',
 '第十一轮TabICL与树模型互补融合实验报告_20261025.md',
 '第十二轮固定TabPFN开发结题报告_20261026.md',
 '第十三轮ERNIE结构特征条件收益实验报告_20261026_续跑1.md',
 '第十四轮P12排序目标适配实验报告_20261026.md',
]
REPORTS = {i+1: 'docs/汇报/' + n for i,n in enumerate(REPORT_NAMES)}
REPORTS[15] = 'docs/项目记录/03_各轮实验/第十五轮/第十五轮TabICL原生微调技术可行性结果_20261026_续跑2.md'
REPORTS[16] = 'docs/汇报/02_各轮实验/第十六轮/第十六轮RNA特征与TabICL适配_24小时精简实验报告_20261027.md'

def existing(round_number, indices=None):
    path = REPORTS[round_number]
    blocks = extract_tables(path)
    if indices is None:
        indices = range(len(blocks))
    text = []
    for i in indices:
        if i < len(blocks):
            name, block = blocks[i]
            text += [f'**原报告数据：{name}。**', block]
    text += ['来源：' + source(path, f'第{round_number}轮原始报告') + '。']
    return '\n\n'.join(text)

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
 'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
BLUE,ORANGE,GREEN,GRAY = '#0072B2','#D55E00','#009E73','#777777'
FIGURE_RECORDS=[]
def finish(fig, name, title, inputs):
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(FIG/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    FIGURE_RECORDS.append({'figure':name,'title':title,'source':inputs})

confirmation = pd.DataFrame([
 ['RF+P',.47772,.47165,.48387],['XGB+P',.48237,.47602,.48867],
 ['CatBoost+PE',.47988,.47394,.48600],['RF+PKE',.48134,.47530,.48741],
 ['三成员等权秩融合',.4905,.4845,.4966]],columns=['recipe','mean','ci_low','ci_high'])
save_table(confirmation,'01_树模型100种子确认')
fig,ax=plt.subplots(figsize=(8,3.8)); y=np.arange(len(confirmation))
ax.errorbar(confirmation['mean'],y,xerr=[confirmation['mean']-confirmation.ci_low,confirmation.ci_high-confirmation['mean']],fmt='o',color=BLUE,capsize=3)
ax.set_yticks(y,confirmation.recipe);ax.invert_yaxis();ax.set_xlabel('平均 Spearman 与95%区间（100随机种子）');ax.set_xlim(.46,.51)
for yi,v in zip(y,confirmation['mean']):ax.text(v+.002,yi-.14,f'{v:.4f}',fontsize=9)
ax.set_title('新数据集：冻结树模型与融合的确认结果')
finish(fig,'01_tree_confirmation','树模型100种子确认',REPORTS[1])

fig,ax=plt.subplots(figsize=(10,2.9))
for yi,length,pos,label in [(1,141,[30,31,32,33,89,90,91,92,127,128,129,130,131],'旧：141 nt，13变化位点'),(0,149,[115,116,117,118,119,133,134,135,136,137,138,139],'新：149 nt，12设计位点')]:
 ax.hlines(yi,1,length,color='#bbbbbb',lw=7);ax.scatter(pos,[yi]*len(pos),s=48,color=BLUE if yi==0 else ORANGE,zorder=3)
ax.set_yticks([0,1],['149 nt 新数据','141 nt 旧数据']);ax.set_xlabel('各自完整序列中的1-based坐标（不表示同源对齐）');ax.set_xlim(0,154);ax.set_ylim(-.5,1.5)
ax.set_title('新旧数据的长度与变化坐标')
finish(fig,'02_dataset_positions','新旧数据坐标', 'docs/项目记录/02_数据与参考/新旧数据突变位点核对_20261021.md')

learn=csv('reports/surrogate_round6_20261024/learning_curve_summary.csv')
save_table(learn,'02_树模型学习曲线')
fig,ax=plt.subplots(figsize=(7,4))
for name,color in [('XGB_P12',BLUE),('RF_P',ORANGE),('F_EQ',GREEN)]:
 d=learn[learn.recipe_id==name].sort_values('n_train');ax.plot(d.n_train,d.spearman,'o-',label=name,color=color)
ax.set_xticks([100,200,400,800,1603]);ax.set_xlabel('训练标签数');ax.set_ylabel('30随机种子平均 Spearman');ax.legend(frameon=False);ax.set_title('树模型学习曲线：标签增加仍有收益')
finish(fig,'03_learning_curve','树模型学习曲线','reports/surrogate_round6_20261024/learning_curve_summary.csv')

tabicl=pd.DataFrame([
 ['第十轮','XGB',.48901,.40948],['第十轮','原融合',.49711,.41275],['第十轮','TabICL',.507121,.41523],
 ['第十一轮','XGB',.4922,.4145],['第十一轮','原融合',.5012,.4184],['第十一轮','TabICL',.512410,.4220],
 ['第十四轮','XGB',.491255,.433322],['第十四轮','原融合',.498587,.442617],['第十四轮','TabICL',.510586,.441440],
 ['第十六轮','TabICL T0',.515081104,.415626803]],columns=['batch','model','random','group'])
save_table(tabicl,'03_TabICL研究对照批次')
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,phase,label in zip(axes,['random','group'],['随机划分','第一片段分组']):
 for i,b in enumerate(['第十轮','第十一轮','第十四轮']):
  d=tabicl[tabicl.batch==b];ax.bar(np.arange(3)+(i-1)*.23,d[phase],width=.22,label=b)
 ax.set_xticks(range(3),['XGB','原融合','TabICL']);ax.set_ylim(0,.62);ax.set_title(label+'：每轮内部同划分比较');ax.set_ylabel('平均 Spearman');ax.axhline(.6,color=GRAY,ls=':',lw=1)
axes[0].legend(frameon=False,fontsize=8);fig.suptitle('批次间种子不同，不以轮次均值差解释方法进步',fontsize=11)
finish(fig,'04_tabicl_controls','TabICL与树模型同轮比较', 'reports/tabicl_round10_20261025/execution/summary.csv; 第十一、十四轮报告')

fig,ax=plt.subplots(figsize=(7,3.4))
labels=['TabICL − 原融合','TabICL − XGB'];values=np.array([.010015,.018111]);lo=np.array([.006285,.013416]);hi=np.array([.013764,.022921])
ax.errorbar(values,[1,0],xerr=[values-lo,hi-values],fmt='o',capsize=4,color=BLUE);ax.set_yticks([1,0],labels);ax.axvline(0,color=GRAY,lw=1);ax.set_xlabel('配对 ΔSpearman，97.5%校正区间');ax.set_title('第十轮：TabICL的同划分收益')
finish(fig,'05_tabicl_paired','TabICL配对收益',REPORTS[10])

ranking=pd.DataFrame([['MLP：MSE',.441619,.375858],['MLP：RankNet',.455765,.388380],['TabICL',.510586,.441440]],columns=['model','random','group'])
save_table(ranking,'04_RankNet匹配对照')
fig,ax=plt.subplots(figsize=(7.2,4));xx=np.arange(3)
ax.bar(xx-.16,ranking.random,.3,label='随机',color=BLUE);ax.bar(xx+.16,ranking.group,.3,label='片段分组',color=ORANGE);ax.set_xticks(xx,ranking.model);ax.set_ylim(0,.6);ax.set_ylabel('平均 Spearman');ax.legend(frameon=False);ax.set_title('第十四轮：排序适配改善MLP，但未超过TabICL')
finish(fig,'06_ranknet','RankNet匹配比较',REPORTS[14])

main16=csv('reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv')
metrics=['spearman','top10_recall','best10_regret','mae','rmse']
summary16=main16.groupby(['phase','unit'])[metrics].mean().reset_index();save_table(summary16,'05_第十六轮三臂指标')
paired16=csv('reports/rna_round16_24h_r1_20261027/paired_summary.csv')
save_table(paired16,'06_第十六轮配对比较')
group16=csv('reports/rna_round16_24h_r1_20261027/group_increment_summary.csv')
spearman16=group16[group16.metric=='spearman'].copy();save_table(spearman16,'07_第十六轮63组全部排序增量')
all16=csv('reports/rna_round16_24h_r1_20261027/all_metrics_per_seed.csv')
aggregate16=all16[all16.unit.isin(['T0','ALL','MOTIF','STRUCTURE','MOTIF_STRUCTURE'])].groupby(['phase','unit'])[metrics].mean().reset_index();save_table(aggregate16,'08_第十六轮特征池指标')
site16=all16[all16.unit.str.startswith('P_SITE_DROP_')].groupby(['phase','unit'])[metrics].mean().reset_index()
base16=summary16[summary16.unit=='T0'].set_index('phase').spearman
site16['delta_vs_T0']=site16.spearman-site16.phase.map(base16);save_table(site16,'09_设计位点整组删除')
cat=csv('reports/rna_round16_24h_r1_20261027/feature_catalog.csv');groups16=js('reports/rna_round16_24h_r1_20261027/groups.json')
group_defs=[]
for name,features in groups16['minimum_groups'].items():
 row=cat[cat.canonical_id.isin(features)]; example='；'.join(row.chinese_name.drop_duplicates().astype(str).head(2))
 group_defs.append([name,len(features),example])
group_defs=pd.DataFrame(group_defs,columns=['最小组','规范列数','定义示例']);save_table(group_defs,'10_52个最小组定义')

fig,axes=plt.subplots(1,3,figsize=(15,10))
d=spearman16[spearman16.phase=='random'].sort_values('mean_paired_delta',ascending=False).reset_index(drop=True)
for ax,part in zip(axes,np.array_split(d,3)):
 y=np.arange(len(part));means=part.mean_paired_delta.to_numpy();lo=part.simultaneous_CI_lower.to_numpy();hi=part.simultaneous_CI_upper.to_numpy()
 ax.errorbar(means,y,xerr=[means-lo,hi-means],fmt='o',ms=3,color=BLUE,capsize=2)
 ax.set_yticks(y,part.unit.str.replace('ADD_GROUP_','',regex=False),fontsize=8);ax.invert_yaxis();ax.axvline(0,color=GRAY,lw=1);ax.set_xlabel('相对T0的配对ΔSpearman');ax.grid(axis='x',alpha=.15)
fig.suptitle('第十六轮：63组追加的随机排序增量（95%同时区间）',fontsize=13)
finish(fig,'07_r16_all_groups','第十六轮63组全部结果','reports/rna_round16_24h_r1_20261027/group_increment_summary.csv')

stage16=js('reports/rna_round16_cost_revision1_20261027/stage_decision.json')
fig,axes=plt.subplots(1,3,figsize=(13,3.8))
for phase,color,offset in [('random',BLUE,-.17),('group',ORANGE,.17)]:
 d=summary16[summary16.phase==phase].set_index('unit').loc[['T0','TF','A0']]
 axes[0].bar(np.arange(3)+offset,d.spearman,.32,label=phase,color=color)
axes[0].set_xticks(range(3),['固定T0','选组TF','微调A0']);axes[0].set_ylim(0,.6);axes[0].set_ylabel('平均 Spearman');axes[0].legend(frameon=False,fontsize=8)
tf_bound=stage16['candidate_decisions']['TF']['cold_ratio_median_known_lower_bound']
axes[1].bar(['TF/T0','A0/T0'],[tf_bound,stage16['candidate_decisions']['A0']['cold_ratio_median']],color=[ORANGE,BLUE]);axes[1].set_ylabel('逐种子冷流程成本比的中位数或下界')
axes[1].annotate('',xy=(0,tf_bound+18),xytext=(0,tf_bound),arrowprops={'arrowstyle':'->','color':ORANGE,'lw':1.5})
axes[1].text(0,tf_bound+20,'TF仅为下界',ha='center',fontsize=8)
axes[1].axhline(50,color=GRAY,ls='--',lw=1);axes[1].set_ylim(0,tf_bound+35)
for ax in axes[:2]:ax.grid(axis='y',alpha=.15)
axes[2].bar(['TF','A0'],[stage16['candidate_decisions'][k]['E2E_401_max_seconds'] for k in ['TF','A0']],color=[ORANGE,BLUE]);axes[2].axhline(60,color=GRAY,ls='--');axes[2].set_ylabel('401条端到端最大秒数（3预定种子）')
fig.suptitle('第十六轮：精度、完整成本与部署计时')
finish(fig,'08_r16_workflows','第十六轮三臂与成本','stage_decision.json; three_arm_per_seed.csv')

fig,axes=plt.subplots(1,2,figsize=(11,3.8))
for ax,phase in zip(axes,['random','group']):
 d=site16[site16.phase==phase];ax.bar(d.unit.str.replace('P_SITE_DROP_','',regex=False),d.delta_vs_T0,color=BLUE);ax.axhline(0,color=GRAY,lw=1);ax.set_title(phase);ax.set_ylabel('删除该位点4列后的ΔSpearman');ax.tick_params(axis='x',rotation=60)
fig.suptitle('第十六轮：12个位点整组删除（描述性均值）')
finish(fig,'09_site_deletion','12位点整组删除','reports/rna_round16_24h_r1_20261027/all_metrics_per_seed.csv')

fig,axes=plt.subplots(1,2,figsize=(11,3.8))
for ax,phase in zip(axes,['random','group']):
 d=aggregate16[aggregate16.phase==phase].set_index('unit').loc[['T0','MOTIF','STRUCTURE','ALL']]
 ax.bar(range(4),d.spearman,color=[BLUE,ORANGE,GREEN,GRAY]);ax.set_xticks(range(4),['P12','+motif池','+结构池','+全部列']);ax.set_ylim(0,.6);ax.set_title(phase);ax.set_ylabel('平均 Spearman')
finish(fig,'10_r16_pools','完整motif与结构池比较','reports/rna_round16_24h_r1_20261027/all_metrics_per_seed.csv')

dist16=csv('reports/rna_round16_24h_r1_20261027/distance_summary.csv');save_table(dist16[dist16.unit.isin(['T0','TF','A0'])],'11_第十六轮三臂距离分层')
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
for ax,phase in zip(axes,['random','group']):
 for arm,color in [('T0',BLUE),('TF',ORANGE),('A0',GREEN)]:
  d=dist16[(dist16.phase==phase)&(dist16.unit==arm)];ax.plot(d.distance.astype(str),d.spearman,'o-',label=arm,color=color)
 ax.set_title(phase);ax.set_xlabel('到当前训练集的12位点最近Hamming距离');ax.set_ylabel('分层 Spearman');ax.legend(frameon=False)
finish(fig,'11_distance','三臂距离分层','reports/rna_round16_24h_r1_20261027/distance_summary.csv')

fig,axes=plt.subplots(1,2,figsize=(10,3.7))
axes[0].bar(['全长P','紧凑P12'],[596,48],color=[GRAY,BLUE]);axes[0].set_ylabel('原始特征列数');axes[0].set_title('固定XGB逐预测等价，装配＋预测中位节省25.1%')
axes[1].bar(['随机','贪心'],[4.798,.760],color=[GRAY,GREEN]);axes[1].set_ylabel('第六轮100种子确认的发现regret');axes[1].set_title('同表有限池、100次新增查询（越低越好）')
finish(fig,'12_encoding_replay','表示成本与有限池发现',REPORTS[2]+'; '+REPORTS[6])

for rel,name in [
 ('reports/rna_round16_24h_r1_20261027/feature_catalog.csv','12_完整逐列目录.csv'),
 ('reports/rna_round16_24h_r1_20261027/selection_frequency.csv','13_选组频率.csv'),
 ('reports/rna_round16_24h_r1_20261027/native_selection_per_seed.csv','14_微调更新与best选择.csv'),
 ('reports/rna_round16_24h_r1_20261027/recipes.csv','15_第十六轮配方与列身份.csv'),
 ('reports/rna_round16_24h_r1_20261027/cost/cold_cost_per_seed.csv','16_第十六轮冷流程成本.csv'),
 ('reports/rna_round16_24h_r1_20261027/cost/end_to_end.csv','17_第十六轮端到端计时.csv'),
 ('reports/dataset_refresh_20261021/final_20261024/development_281_recipes.csv','18_第一轮281配方开发.csv'),
 ('reports/dataset_refresh_20261021/final_20261024/confirmation_frozen_top3_rank_fusion.csv','19_第一轮融合100种子.csv')]:
 shutil.copyfile(ROOT/rel,DATA/name);SOURCES.append({'path':rel,'role':'随文机器可读表'})

def image(name, caption):
    return f'![{caption}](figures/{name}.png)\n\n*{caption}。矢量版：[SVG](figures/{name}.svg)。*'

PARTS=[]
def add(text): PARTS.append(textwrap.dedent(text).strip())

add('''
# FMN核糖开关新数据集启用后完整研究汇总

编制日期：2026-10-27。数据版本：fad_latest_20261021。范围：新数据导入、特征与模型重建、第一至第十六轮研究、诊断与方法调研、已完成与未完成任务、后续执行建议。结果依据为本地已回收的报告、逐种子指标和机读阶段决定；后台任务状态使用各文件记录的快照时间。

## 1. 核心结果与当前研究位置

新数据体系已建立经过100随机种子确认的树模型基线，并通过多个同划分开发比较确定固定TabICLv2＋P12为当前研究强对照。第一轮树模型等权秩融合平均Spearman为0.4905；固定TabICL在多个各含30随机种子的开发批次中约为0.50—0.52。第十六轮固定T0为0.515081，训练内选组TF为0.500000，原生微调A0为0.513333。新增流程没有获得超过固定T0的有效开发收益。

| 当前可引用结论 | 数值与证据等级 | 研究含义 |
|---|---|---|
| 树模型融合确认 | 第一轮100随机种子0.4905，95%区间[0.4845,0.4966] | 正式确认基线 |
| 紧凑位点表示 | P12为48列；固定XGB与全长596列逐预测完全一致 | 保持精度、减少表示成本 |
| TabICL同划分收益 | 第十轮0.507121，对原融合配对+0.010015 | 支持选为研究强对照 |
| 固定TabICL最新开发 | 第十六轮T0=0.515081，30随机种子 | 开发结果，尚无100种子确认 |
| RNA特征与motif组追加 | 第十六轮63个组完成30随机＋30分组比较 | 随机排序无组建立正向同时区间证据 |
| 训练内选组 | TF−T0=−0.015082 | 不替换固定T0 |
| 原生任务微调 | A0−T0=−0.001748，校正区间跨零 | 已完成本配置评价，未显示收益 |
| 有限池选样 | 第六轮100种子贪心相对随机平均regret改善4.037 | 同表回放证据，与代理精度和新序列发现分别解释 |
| 尚未完成部分 | 第十六轮逐列后台批、完整背景组删除和AF | 不计为已完成负结果 |
| 当前阶段 | 未有冻结流程经100新种子确认平均Spearman≥0.60 | 继续处于代理模型研究阶段 |

本文中“已完成”仅对应明确的完成范围。第十六轮精简主批完成，不等于原始全列矩阵完成；第十五轮的失败终态保留，但第十六轮已另外完成60个真实划分的原生微调，当前不能再说“微调尚无真实数据结果”。
''')
add(image('01_tree_confirmation','图1　新数据集树模型与融合的100种子确认结果'))

add('''
**阅读导航：** [数据变化](#2-数据更新研究体系发生了哪些变化) · [评价方法](#3-评价方法与数值解释) · [逐轮总表](#4-新数据启用后的工作总表) · [树模型重跑](#5-第一轮树模型重跑结构与参考补充) · [特征与树模型优化](#6-第二至第五轮表示压缩选择调参与损失) · [学习曲线与回放](#7-第六与第七轮标签量有限池发现和反馈重训) · [互作与RNA-FM](#8-第八与第九轮互作模型片段核和rna预训练表示) · [TabICL与TabPFN](#9-第十至第十二轮选用tabicl及基础模型比较) · [结构读出与排序](#10-第十三至第十五轮结构读出排序目标与技术可行性) · [最新第十六轮](#11-第十六轮motif结构与tabicl任务适配的系统比较) · [未完成与限制](#14-未完成事项已知问题与证据边界) · [补充任务与执行指令](#15-后续工作哪些需要补哪些不应重复)。
''')

add('''
## 2. 数据更新：研究体系发生了哪些变化

| 项目 | 退役旧数据 | 当前新数据 |
|---|---|---|
| 序列数 | 2000条 | 2004条唯一序列 |
| 长度 | 全部141 nt | 全部149 nt |
| 变化／设计位置，1-based | 30–33、89–92、127–131，共13位 | 115–119、133–139，共12位 |
| 固定骨架 | 旧141 nt骨架 | 新149 nt骨架 |
| 完整序列重合 | 与新表0条 | 与旧表0条 |
| 参考身份 | 历史参考，仅归档 | 当前说明文档提供149 nt原始参考，与新表首行相同 |
| 当前训练资格 | 退役，不进入运行时 | 唯一活动来源 |
| 性能结果 | 历史背景 | 必须在新表重新建立 |

旧两份1000行原始Excel的合并序列集合，已经与退役标准表2000条序列完全核对。新旧差异不能用“旧序列插入8个碱基、原位点整体平移”解释：屏蔽各自变化位点后，在只允许插入8个碱基的约束模型下，仍至少有51处固定骨架不一致。这是该对齐模型下的差异下界，不是突变历史或确定同源映射。

当前序列在12个位点之外全部与新参考一致。115–117片段分布为GCC 1条、AAA 599条、ACC 803条、UUU 601条；116与117位在当前表逐行相同。因此12个变化坐标并不等于12个独立采样自由度。第一片段115–119只有24种，第二片段133–139有1885种，联合完整序列有2004种。

历史性能只作背景：旧141 nt体系的v8融合100种子参照约0.375，旧固定1800/200划分的约0.506是单划分结果。它们与新数据的0.4905或TabICL约0.51不是同一数据和评价条件，不能将跨数据差值解释为方法改进，也不能因旧单划分0.506接近新多种子均值就判定没有进展。

| 当前GBSA表值描述 | 数值 |
|---|---:|
| 均值 | −52.259116 |
| 标准差，样本标准差 | 6.034164 |
| 最低值 | −70.951155 |
| 25%分位数 | −56.343788 |
| 中位数 | −52.749904 |
| 75%分位数 | −48.725719 |
| 最高值 | −26.756609 |

目标映射为原表MMGBSA→gbsa，越低越优。Docking Score→dock仅供独立的可用性辅助研究；主线不读取dock、组合标签或其他目标派生输入。LEN在当前表恒定。原说明未给出能量单位与完整GBSA生成协议，本文使用“表内gbsa单位”。

数据入口为data/active_dataset.json与data/registry.csv共同指定的data/latest_20261021/dataset.csv。历史141 nt数据、结构缓存、旧坐标及旧模型结果不迁移到新任务。参考说明给出的理论计数16777316与4^12=16777216相差100；实际允许设计空间还取决于位点限制，不能直接用4^12代替。
''')
add(image('02_dataset_positions','图2　新旧序列长度与各自变化位置；图中坐标不表示同源对齐'))
add('来源：'+source('docs/项目记录/02_数据与参考/新旧数据突变位点核对_20261021.md','新旧坐标审计')+'；'+source('data/latest_20261021/reference.json','当前参考')+'；'+source('data/latest_20261021/manifest.json','导入身份')+'。')

add('''
## 3. 评价方法与数值解释

随机开发通常采用30个共同种子，每次约80%训练、20%测试；2004行时对应1603/401。片段分组另用30个共同种子，115–119的相同片段整组划分，确保外测试第一片段不在外训练中。确认使用冻结配方后的100个新随机种子。各轮不同种子集合，不用跨轮均值差推断改进。

| 指标 | 具体含义 | 有利方向 |
|---|---|---|
| Spearman | 预测次序与真实GBSA次序的一致程度，Windows按rankdata＋pearsonr计算 | 越高越好；0.51不是51%准确率 |
| top10% recall | 按预测选出的前10%中，覆盖真实前10%的比例 | 越高越好 |
| best10 regret | 预测最低十条中的最低真实GBSA，减整个测试集最低GBSA | 越低越好 |
| 回放发现regret | 新增查询中最低真实GBSA，减固定候选池最低GBSA | 越低越好；不含初始已知样本 |
| MAE／RMSE | 原GBSA尺度上的能量数值误差 | 越低越好；排序分数不计算 |
| 最近训练距离 | 12位点到当前训练集的最小Hamming距离 | 描述覆盖与分布，不直接当因果解释 |

配方选择、监督特征选择、融合权重选择、PCA、标准化和目标变换均限定在相应训练部分。外测试不用于选参数、选特征或早停。配对区间以种子差值重采样；100个重划分不是100个独立外部数据集。不同轮次的多重比较校正范围不同，表内保留原95%、97.5%或98.3333%区间，不把它们混为一个统一显著性门槛。

```mermaid
flowchart LR
    accTitle: Current dataset research workflow
    accDescr: Current sequences enter isolated feature extraction and shared outer splits. Selection is restricted to training data and fixed methods are compared on the same test rows.
    current_data["2004条149 nt当前数据"] --> features["P12、序列、motif与结构特征"]
    current_data --> shared_split["随机／第一片段分组外层划分"]
    features --> training_only["训练内处理、选择或微调"]
    shared_split --> training_only
    training_only --> fixed_tree["冻结树模型及原融合"]
    training_only --> fixed_tabicl["固定TabICL T0"]
    training_only --> candidates["独立候选TF／A0"]
    fixed_tree --> matched_eval["相同测试行：排序、顶部、距离与成本"]
    fixed_tabicl --> matched_eval
    candidates --> matched_eval
    matched_eval --> decision["范围完整性、预定收益门槛及确认资格"]
```

低GBSA排序一致性、顶部发现和实际查询效率是三个不同终点。全表排序改善不能直接推出最优候选发现改善；表内回放的发现收益也不能直接推出新序列GBSA、MD或湿实验收益。

## 4. 新数据启用后的工作总表

| 轮次／工作 | 核心问题 | 评价与完成情况 | 结论 |
|---|---|---|---|
| 导入与隔离 | 数据身份、参考与坐标是否可追溯 | 2004条149 nt，零旧表重合，原件与退役数据保留 | 建立新体系 |
| 第一轮 | 传统模型与序列／结构配方重建 | 281配方×30随机开发；冻结模型100确认；30分组；参考补充独立确认 | 融合0.4905 |
| 第二轮 | P12、局部互作与结构摘要 | 30随机＋30分组，预定成本路线100确认 | P12对XGB等价；新增排序路线未晋级 |
| 第三轮 | 组选择与权重融合 | 30随机＋30分组 | 未超过固定路线 |
| 第四轮 | XGB训练内调参 | 30随机＋30分组 | 不替换固定XGB |
| 第五轮 | 稳健损失与顶部加权 | 30随机＋30分组 | 顶部发现未获益 |
| 第六轮 | 标签量与有限池查询 | 学习曲线30种子；回放30开发＋100确认 | 贪心改善发现，holdout排序未改善 |
| 第七轮 | 每批反馈重训的价值 | 30随机回放种子 | 动态XGB优于静态；RF不替换 |
| 第八轮 | 显式互作与双片段核 | 30随机＋30分组 | 核接近融合，未晋级 |
| 第九轮 | RNA-FM预训练表示 | 30随机＋30分组、随机编码器对照 | 未证实预训练权重增量优势 |
| 第十轮 | 固定TabICLv2 | 30随机＋30分组，300输出 | 相对融合配对+0.010015 |
| 第十一轮 | TabICL与树模型等权融合 | 30随机＋30分组，420输出 | 两融合低于TabICL |
| 第十二轮 | 固定TabPFN P12／C12 | 实现失败停止，TabPFN有效预测0份 | 效果未评估 |
| 第十三轮 | ERNIE结构读出 | 独立B子集30随机＋30分组，480预测 | B−T=−0.006687 |
| 第十四轮 | MLP成对排序目标 | 30随机＋30分组，420输出、1716拟合 | RankNet优于匹配MLP，低于TabICL |
| 第十五轮 | 原生微调技术可行性 | 合成标签技术批，原尝试与两次续跑保留；无梯度更新 | 失败结题，不能判断科学效果 |
| 第十六轮主批 | 全特征组追加、FSEL、原生适配 | 63组、聚合池、12位点删除、T0/TF/A0；60划分11280开发单位；验收通过 | 精简范围完成，TF/A0不晋级 |
| 第十六轮后台批 | 4946列逐一追加、48列逐一删除 | 3080Ti独立299700输出计划，本地仅有启动快照 | 不完整单列，不提前给科学结论 |
| 配套研究 | 瓶颈诊断、成本、文献与方法依据 | 保存预测只读诊断；52页调研报告与证据表；适配源码核对 | 支持研究选择，不替代项目实测 |
''')

add('''
## 5. 第一轮：树模型重跑、结构与参考补充

### 5.1 特征和配方范围

P为全长位置独热596列；K为全序列1–3 mer频率84列；W为12位点周围局部二核苷酸窗口；E为12位点两两碱基组合1056列；N为按当前149 nt序列重新计算的NUPACK特征。PKWE的15个非空组合与含N的16个组合，形成31种输入。配对Ridge、SVR、RF、ET、GBR、XGB、LGBM、CatBoost八种方法，共248基础配方；加上折内特征选择／目标变换且去除重复后，共281个唯一配方、8430开发单元。

八种方法各自最好的基础配方开发均值分别为：XGB/P 0.48759，CatBoost/PE 0.48636，RF/PKE 0.48601，GBR/PE 0.48216，LGBM/P 0.47663，Ridge/PW 0.46931，SVR/WE 0.46908，ET/PKN 0.43549。这些是开发选择结果，不与后续确认均值合并。

折内选择／目标变换中最好的XGB/PKWEN/all/rank为0.46368，没有进入冻结前三。60个SVR＋rank单元产生常数预测，原始Spearman保留NaN；第一轮按当时冻结的配方排名规则将已审计常数预测记为零参与排名。该历史规则只适用于该明确情形，不推广为缺失填零。

### 5.2 冻结模型100种子确认与片段外推

冻结前三为XGB＋P、CatBoost＋PE、RF＋PKE；RF＋P为预设基线。等权融合聚合三个成员的预测秩，输出只有排序含义。相对RF，融合配对+0.01275，95%区间[0.00989,0.01557]，81/0/19胜平负；相对XGB，配对+0.00811，区间[0.00654,0.00971]，85/0/15。
''')
add(existing(1,[0,1]))
add('''
### 5.3 GPU网络、参考序列补充与dock支线

GPU基线30种子均值：CNN＋P 0.44887；MLP＋P 0.42122；MLP＋PKWE 0.42314；MLP＋PKWEN 0.41400。它们在本次已测容量与预算下低于冻结树模型。

新参考衍生H为突变描述，S为近似堆叠，D为参考相关NUPACK缺陷／概率。独立参考补充开发1440单元后，以ET＋PKWE为匹配基线进行100种子确认；下表的增益是ET内部增益，不能加到主线融合0.4905上。
''')
add(existing(1,[2]))
add('''
GPU参考特征MLP＋PKWENHSD为0.41804，相对同网络PKWEN配对+0.00404，95%区间[0.00099,0.00698]，22/0/8；未达平均增益至少0.005的预定门槛，因此未确认。

dock支线在30配对种子上，观测dock辅助相对GBSA-only的增益为P输入+0.16543、PKWEN输入+0.16391；这是候选预测时已拥有实际dock的可用性上界。训练内预测dock辅助分别−0.03218、−0.01205，没有改善。正式序列主线仍不读取dock，观测辅助不能作为可扩展序列预测收益。

### 5.4 第一轮融合的顶部发现补充

复用已有预测得到：融合100随机确认top10%召回0.3688、best10 regret 1.3112；相对RF的召回只增加0.00171，regret增加0.36839。融合的排序优势没有转化为全面的顶部发现优势。
''')

add('''
## 6. 第二至第五轮：表示压缩、选择、调参与损失

### 6.1 第二轮：P12及条件特征

全长P为596列，P12为48列；训练去常数后两者中位均为45列。固定XGB在30随机、30分组和100新确认种子中逐条预测全部相同。矩阵从约4.78 MB降至0.385 MB；确认阶段装配＋批量预测耗时中位节省25.1%，训练耗时没有实质差异。

新增互作E1/E2/Ec、紧凑N摘要Nc以及H/D没有形成可替代强序列主线的共同收益。第二轮固定原融合在100新确认种子为0.4930，相对RF配对+0.0134；它与第一轮0.4905是同一固定流程在另一组种子的评价，不能将差值当方法进步。
''')
add(existing(2,[1,2]))
add(image('12_encoding_replay','图3　P12表示成本与第六轮有限池发现结果，两个面板对应不同研究问题'))
add('''
### 6.2 第三轮：训练内组选择和融合权重

在P12固定输入上，对第一片段内部十组位置对选择1组或2组，两个训练内验证折选组后用完整外训练重训。S01−固定XGB为+0.0020，区间跨零；S02为+0.0015，区间也跨零，均未达+0.005门槛。选组跨种子一致性有限，随机Jaccard约0.223/0.202。

融合权重在训练内的七个固定权重点选择。选权重F_W3相对等权F_EQ的随机配对−0.00187，95%区间[−0.00345,−0.00050]；片段分组−0.00256。额外内层选择成本没有换来优势。
''')
add(existing(3,[0,1,3]))
add('''
### 6.3 第四轮：有限XGB参数格

12套参数、三个训练内折，只变动树深、min_child_weight、正则化、采样及预定学习率／树数组合。T01选择后完整重训；F_T只替换原融合中的XGB成员。调参XGB随机配对−0.00170，替换融合+0.00024，均未达到完整晋级门槛。
''')
add(existing(4,[0,1]))
add('''
### 6.4 第五轮：稳健损失和顶部加权

固定P12和XGB参数，比较Pseudo-Huber损失L1、低GBSA前20%权重为2的平方误差L2。阈值和尺度均由当前训练部分计算。L1的随机Spearman约增加0.006，但best10 regret增加约0.9801；L2排序约增加0.0031，regret增加约0.4511。按本轮顶部发现目标，不替换原平方误差。
''')
add(existing(5,[0,1]))

add('''
## 7. 第六与第七轮：标签量、有限池发现和反馈重训

### 7.1 学习曲线

每种子固定401条holdout，其他1603条按与标签无关顺序建立100、200、400、800、1603条嵌套训练集。固定XGB从约0.309升至0.486，原融合从约0.312升至0.493。已测树模型仍受标签量影响；该曲线不能直接给出TabICL的样本量需求或0.60可达性。
''')
add(image('03_learning_curve','图4　同一holdout下的树模型标签量学习曲线'))
add(existing(6,[0]))
add('''
### 7.2 第六轮：贪心与随机查询

从200条已知出发，在1403条固定候选池中分五批、每批20条查询并重训。标签全部由当前已有表回放；没有新增真实GBSA计算。开发30种子后，唯一贪心策略进入100新种子确认。

确认时贪心相对随机平均发现regret改善4.037，95%区间[3.437,4.616]，中位改善4.930，86/6/8胜平负，P0顶部召回增加0.180；重训后的holdout Spearman差−0.013。结论是有限池发现更有效，而非代理全局排序同步更好。
''')
add(existing(6,[2,3]))
add('''
### 7.3 第七轮：反馈重训是否值得

保持相同200起始、1403候选池、401 holdout和100新增预算。静态XGB只在初始200条拟合一次，动态XGB每返回20条标签重训。动态XGB比静态平均发现regret改善0.760，97.5%区间[0.185,1.355]；最大六个正收益种子占净收益82.3%，收益有集中性。

动态RF比动态XGB平均regret改善0.528，但顶部召回只多0.0019，未达0.02门槛；18/30种子regret持平，不替换。共同最终holdout评估均用同规格XGB，避免把不同评估模型当作选样收益。
''')
add(existing(7,[1,2]))

add('''
## 8. 第八与第九轮：互作模型、片段核和RNA预训练表示

### 8.1 显式互作与片段核

比较分组正则化主效应＋二阶互作、双片段核回归和低秩二阶互作，均在三个训练内折选择有限参数。双片段核随机0.4988，接近同轮融合0.4986，配对+0.0002且校正区间跨零；分组正则化在分组评价局部有优势，但随机主终点低于融合。较低成本可作为取舍，却没有触发替代主线的完整条件。
''')
add(existing(8,[0,1]))
add('''
### 8.2 RNA-FM冻结表示

完整149 nt进入冻结RNA-FM，第12层640维读出。ORDERED拼接12设计位点得7680维，POOL分别平均两片段得1280维；训练内标准化、64维PCA与岭回归头。配备同架构随机编码器作为机制对照，所有参数和PCA均在训练内确定。

预训练联合有序表示为0.4726，相对同头P12为+0.0157，但相对匹配随机编码器为−0.0100，相对固定融合为−0.0231。说明本配置有表示转换效果，但未证实预训练权重的额外价值，不能直接宣称RNA预训练在本任务无效。
''')
add(existing(9,[0]))

add('''
## 9. 第十至第十二轮：选用TabICL及基础模型比较

### 9.1 树模型与TabICL的选择依据

树模型是适合小样本、离散输入和非线性回归的可靠起点。本项目没有证据表明树模型原理不合理，也不能说它不能学习位点互作。替换研究重点的直接依据是同划分实测收益，以及已测树模型表示／调参路线的增益有限。

固定TabICL具有表格任务预训练基础，在当前外训练样本及标签上建立预测上下文。它并非RNA专用结构模型；其预训练权重未在第十轮更新。官方版本2.2.0，源码c91f00df184a5097e584cb376f7e699e9f3444c4，权重tabicl-regressor-v2-20260212.ckpt。输入为P12，FP32，八视图、none/power、latin、关闭AMP/FA3/TF32/KV缓存，输出还原后取均值。

P12属于紧凑表示，八视图属于固定模型推理配置；训练内预处理和片段分组属于评价规范。不能把它们统称为新增算法，也不能把TabICL收益归因于P12压缩，因为固定XGB对P12和全长输入已逐预测等价。
''')
add(existing(10,[0,1]))
add(image('04_tabicl_controls','图5　多个开发批次内部的模型对比；不同批次不相互作配对'))
add(image('05_tabicl_paired','图6　第十轮同划分校正配对收益'))
add('''
### 9.2 第十一轮：简单增加树成员没有进一步提高

F_TX为TabICL与XGB等权秩融合；F_T3为TabICL与三个树成员各占四分之一。TabICL八视图先聚合成一个模型输出，不作八个成员重复加权。固定TabICL为0.512410，F_TX为0.508770，F_T3为0.507493；配对分别−0.003640、−0.004916。冷流程相对TabICL的中位成本约1.22倍和39.62倍。

这约束的是两个固定等权规则，不能推出任何融合都无效；现有证据不支持继续无差别增加这些成员。
''')
add(existing(11,[0,1]))
add('''
### 9.3 第十二轮：TabPFN尚无可评价科学结果

计划比较P12独热与C12原生类别输入，官方源码v8.2.0、TabPFN-v2回归checkpoint与fit_with_cache固定。P12和C12在每个外层建立独立训练上下文，外测试只变换／预测。最终状态为CLOSED_FAILED_IMPLEMENTATION：TabPFN有效预测0份，不能判断其是否优于TabICL。

已有19份部分预测属于TabICL和树参照，不构成完整配对比较。该任务保持关闭，已有实现修复不表示可以继续调用；本报告不提出自动重启该轮。科学效果未评估与完成负结果分开保存。
''')
add('来源：'+source(REPORTS[12],'TabPFN关闭状态')+'。')

add('''
## 10. 第十三至第十五轮：结构读出、排序目标与技术可行性

### 10.1 第十三轮ERNIE结构读出B子集

以完整149 nt输入冻结ERNIE-RNA，读取固定最后层第6头、66列对称softmax前分数，加到P12上送入固定TabICL。随机编码器与结构先验为机制对照。正式完成的是独立B子集480份预测，不把原A/B联合600份计划写成完成。

B随机0.497565，匹配T为0.504252，配对−0.006687，97.5%区间[−0.013518,0.000014]，12/0/18。分组B−T约−0.026201；所测结构读出未提供足够条件收益。
''')
add(existing(13,[0,1]))
add('''
### 10.2 第十四轮：匹配MLP上的RankNet

M/R共享48→128→64→1网络、GELU、Dropout0.1，共14593参数。共享初始化、小批和Dropout随机流；每拟合1200次更新，无早停。四套有限学习率／权重衰减设置由三个训练内折选择。M预测原始GBSA，R学习低分优先的成对次序，同值对排除，样本对不增加独立标签数量。

R相对M随机+0.014146，97.5%区间[0.009257,0.019063]，26/0/4；但相对T为−0.054822，区间[−0.064092,−0.046231]，0/0/30。该收益属于完整匹配适配流程，不能全部归因于一个损失公式，也不能转加到TabICL。R的随机best10 regret高于M，排序与顶部发现并非同步。
''')
add(existing(14,[0,1]))
add(image('06_ranknet','图7　RankNet改善匹配MLP，仍低于固定TabICL'))
add('''
完整开发为60外层、420份预测、1716次MLP拟合；六个预定独立重复的MLP预测最大差0。R/T完整冷流程逐种子比的中位数15.610898；随机完整冷流程中位R为131.22秒、T为8.62秒。资源／完整性门槛通过，科学收益和0.60入口未通过。

### 10.3 第十五轮技术批的证据位置

第十五轮只使用合成标签，原批及两次续跑均保留。最终原生尝试2/2，完成0，梯度更新0、预测0；状态STOPPED_IMPLEMENTATION_NATIVE_ATTEMPTS_EXHAUSTED。可学习参数28544983个，另有8个原生固定RoPE频率标量；参数清单与优化器清单核对通过。终态是实现验证未完成，不能当作GBSA微调无效。

第十六轮使用独立授权与预算完成真实数据A0，因此第十五轮的失败不再是当前微调研究的终点；两轮身份与调用账仍分别保留。
''')
add('来源：'+source(REPORTS[15],'第十五轮技术批最终状态')+'。')

add('''
## 11. 第十六轮：motif、结构与TabICL任务适配的系统比较

### 11.1 特征目录与实际完成范围

本轮已经覆盖全序列词频、片段模式、motif增失、位点互作、结构状态、可及性和motif—结构交叉。不能再把“motif和原生微调尚未正式比较”作为当前状态。

| 目录／任务 | 数量或范围 | 当前状态 |
|---|---:|---|
| 原始目录行 | 4967 | 保留定义、公式、坐标、来源和状态 |
| 规范增量列 | 4946 | 已有无标签装配；目录行状态与列级评价状态分列 |
| 数学别名 | 21 | 不作为额外独立列 |
| 全表恒定目录行 | 818 | 不填成零增益 |
| 最小组 | 52 | 已完成组级追加评价 |
| 最小组及父组 | 63 | 30随机＋30分组全部比较 |
| 固定配方表 | 80行，79个唯一输入集合 | ALL与MOTIF_STRUCTURE为同一输入别名 |
| 精简主批 | 每划分188开发单位，共11280 | 已完成并独立验收 |
| 三臂 | 固定T0、训练内选组TF、P12微调A0 | 60外层完成 |
| 12设计位点整组删除 | 每次移除一个位置的4列 | 已完成 |
| 4946列逐一追加＋48独热列逐一删除 | 3080Ti独立后台批 | 未完整回收，不写完成 |
| 完整背景组删除、AF | 原始完整矩阵的其他部分 | 暂缓／未准入，不是负结果 |

“已装配”与“列级效应已评价”是两件事。目录的GENERATED／DEFINED／MATHEMATICAL_ALIAS身份不覆盖evaluation_status；每个列的定义与实际计算状态均可在完整目录查到。

### 11.2 各类特征具体表达什么

| 家族 | 范围与含义 | 与此前工作关系 |
|---|---|---|
| K | 全长1–3 mer频率 | 复用既有全序列统计 |
| W | 第一、第二设计片段周围局部窗口 | 复用并按片段分组 |
| E | 第一片段内、第二片段内、跨片段二阶碱基组合 | 复用显式互作 |
| H | 相对新参考的突变描述 | 新参考定义 |
| S | 邻近碱基近似堆叠读出 | 确定性序列描述，不等同真实结合能 |
| G4 | 全长4-mer频率 | 增加较长短词统计 |
| L | 两设计片段的2/3/4-mer模式 | 位置限定的片段特征 |
| MC | 相对参考的2/3/4-mer获得与丢失 | motif增失，不是已确认结合位点注释 |
| TRI | 片段内及跨片段三阶组合读出 | 表达更高阶组合 |
| N／Nc | 全序列NUPACK、设计位点与局部摘要 | 当前149 nt重新计算 |
| D | 相对新参考的缺陷／配对概率 | 参考相关结构 |
| C | 可及性、配对质量、位点茎环类别、全局状态与拓扑、参考配对变化 | 新结构读出 |
| MS | motif频率与未配对、茎、边界、可及性的交叉 | 显式联系片段模式与预测结构 |

motif池预先包括K/W/E/H/S/G4/L/MC/TRI；结构池包括N/D/C/MS。这里的motif主要为统计或结构定义的模式，不能自动命名为经实验证实的FMN结合口袋或生物学功能基序。
''')
add(table(group_defs))
add('完整逐列定义：[4967行目录](tables/12_完整逐列目录.csv)；[固定配方与列身份](tables/15_第十六轮配方与列身份.csv)。')

add('''
### 11.3 全部63个组的随机排序增量

下表对每个预定组均保留结果，不只挑最好的组。Δ为候选−同划分T0；区间为本轮共同种子重采样的95%同时区间。随机63组中46组为负向同时区间，17组方向未建立，没有正向同时区间成立的组。点区间与同时区间不同：某个点区间不跨零不代表多组比较后的方向已确定。
''')
show=spearman16[spearman16.phase=='random'][['unit','candidate_mean','mean_paired_delta','simultaneous_CI_lower','simultaneous_CI_upper','wins','ties','losses','stable_sign']].copy()
show.columns=['追加组','平均Spearman','配对Δ','同时区间下界','同时区间上界','胜','平','负','方向状态'];show['追加组']=show['追加组'].str.replace('ADD_GROUP_','',regex=False)
add(table(show))
add(image('07_r16_all_groups','图8　63个组的随机排序增量及同时区间；各面板横轴范围不同，按标注刻度比较'))
add('''
最高均值的TRI1为0.515547，Δ约+0.000466；MC3_loss为0.515354，Δ约+0.000272。两者同时区间均跨零，增益量级也低于预设0.005。它们可以保留为明确的探索观察，不能依据外测试排名重新挑组并宣称新方法成立。完整随机与分组全部增量见[126行排序表](tables/07_第十六轮63组全部排序增量.csv)。

### 11.4 整体motif／结构池与位点删除

所有聚合池都在P12之上追加；MOTIF_STRUCTURE与ALL输入完全一致，两个名字不构成独立实验。
''')
add(table(aggregate16))
add(image('10_r16_pools','图9　P12、motif池、结构池与ALL的同划分比较'))
add('删除一个设计位点的4列，检验的是该位点在当前固定模型和其他全部设计位点已知时的条件作用。116/117在当前表完全相关，单独删掉一个位点仍可能由另一个替代；删项效应不能直接当作生物学重要性或因果贡献。')
add(table(site16[['phase','unit','spearman','delta_vs_T0','top10_recall','best10_regret']]))
add(image('09_site_deletion','图10　12位点整组删除的描述性排序变化'))

add('''
### 11.5 训练内选组TF与原生微调A0

TF在每个外训练内部使用两个同类型验证划分。一个最小组必须两折均为正，平均增益至少0.005；按平均增益、原始列数和组ID排序，最多取3组，没有合格组退回P12。选择过程不读取外测试。

A0仅使用P12，从同一原始checkpoint开始全参数原生微调，AdamW、学习率1e−5、weight_decay0.01、梯度裁剪1，最多30 epoch、cosine warmup0.1；pinball训练损失，MSE早停patience8、min_delta1e−4。训练／验证2视图，部署8视图。初始权重参与best选择；恢复best后，以完整外训练D重新建立部署上下文，外测试只预测。

这是一套分布回归任务适配，不是直接优化Spearman的RankNet训练。原生微调与训练内选组没有组合成AF；AF未获得资源准入，不能用A0结果评价AF。
''')
add(table(summary16))
add('下表保留主要排序比较原98.3333%校正区间，AF暂缓后没有放宽阈值。')
pcols=[c for c in ['phase','unit','metric','pipeline_pairs','mean_paired_delta','CI_lower','CI_upper','wins','ties','losses'] if c in paired16.columns]
add(table(paired16[(paired16.metric=='spearman') & paired16.unit.isin(['TF','A0'])][pcols]))
native=csv('reports/rna_round16_24h_r1_20261027/native_selection_per_seed.csv')
native_summary=native.groupby('phase').agg(划分数=('seed','size'),初始权重入选次数=('selected_initial','sum'),更新总数=('updates','sum'),更新中位数=('updates','median'),更新最小值=('updates','min'),更新最大值=('updates','max'),best_epoch中位数=('selected_epoch','median')).reset_index()
add(table(native_summary))
add('两类任务各有11/30划分选择初始状态，其余划分选择更新后的状态；不能将初始状态入选等同于没有发生训练。随机362次、分组450次更新为主60划分统计，不含预定独立重复。A0随机召回有小幅增加，但排序未获益、best10 regret增加约0.0925；分组排序约+0.00107且区间跨零。整体保留固定T0。')
add(image('08_r16_workflows','图11　TF与A0的精度、完整冷流程成本和端到端耗时'))

add('''
### 11.6 完整成本、距离与独立验收

| 项目 | TF | A0 |
|---|---:|---:|
| 完整冷流程／同种子T0比值的中位数 | 24.178525 | 10.534463 |
| 单条端到端最大秒数，3预定种子 | 10.422144 | 10.124149 |
| 401条端到端最大秒数，3预定种子 | 86.009664 | 9.321901 |
| 401条端到端≤60秒 | 未通过 | 通过 |
| 随机平均排序收益门槛 | 未通过 | 未通过 |
| 确认资格 | 否 | 否 |

冷流程包括相应特征物理提取、资产、装配、加载、上下文及预测；共享结构成本不除以60摊薄。逐种子计算比值再取中位数，不用两个耗时中位数相除替代。纯驻留推理不能替代端到端计时。
''')
add(table(dist16[dist16.unit.isin(['T0','TF','A0'])]))
add(image('11_distance','图12　三臂按最近训练距离的排序表现；不同层样本组成不同'))
add('精简主批11280/11280开发单位完成；保存数组审计PASS，预定复跑PASS，包括24次固定上下文重建、6次零更新核对与6次完整原生重复。完整原始矩阵完成标志仍为False。')
for path,role in [
 ('reports/rna_round16_24h_r1_20261027/stage_decision.json','第十六轮阶段决定'),
 ('reports/rna_round16_24h_r1_20261027/completion_gate.json','精简完成范围'),
 ('reports/rna_round16_24h_r1_20261027/independent_array_audit.json','保存数组独立审计'),
 ('reports/rna_round16_24h_r1_20261027/post_replay/independent_model_replay.json','预定独立重复')]:
 add('证据：'+source(path,role)+'。')

add('''
### 11.7 3080Ti后台逐列批：仅报告本地启动快照

最近已回收的启动记录为北京时间2026-10-27 12:19:34，状态RUNNING_BACKGROUND。实际设备RTX3080Ti、12 GiB，独立Windows目录C:\\Users\\zh\\project\\FMN_R16_COLUMNS_20261027。每种子4946列单加、48个P12独热列单删及自身T0，共4995输出；60划分总299700输出，最多2397600逻辑视图。列增量必须使用同3080硬件、同种子基线，不能混用5090预测。

合成技术检查4次上下文、4次预测、32视图通过；顺序／并发吞吐比1.100855，按既定至少1.1倍规则采用2进程。完整树RSS≤20 GiB、设备已用显存≤11 GiB、CPU线程总数2。未计常数复用耗时投影4.70天，冻结上限9.49天；这只是启动时估计。启动快照保存两种子各28单位，不代表当前实时进度。

本报告未连接远端查询或启动监控。后台逐列完成、原始完整矩阵完成、精简主批完成三种身份分别判断。后台完成后，仍不能将未做的完整背景组删除及AF写成完成。
''')
add('来源：'+source('docs/项目记录/03_各轮实验/第十六轮/第十六轮3080后台逐列批启动与资源记录_20261027.md','后台启动快照')+'。')

add('''
## 12. 已有证据如何解释全序列、motif与模型选择

### 12.1 全序列已经参与评价

最初P为完整149 nt独热，K为全长短词，N为全长结构；RNA-FM和ERNIE也接收完整序列。选择P12是因为当前骨架固定，12个位点足以确定样本的完整序列，而非判断其余位置没有生物学作用。全长确定性表示可能改变归纳方式，但不会凭空增加这张固定骨架表中未提供的序列信息。

### 12.2 motif已经有系统的统计与结构比较

第十六轮已经评价motif增失、片段模式、高阶组合、motif—结构交叉和池级输入。随机63组同时区间没有建立正增益，训练内选组TF也低于T0。因此当前更准确的结论是“已测有限目录在固定TabICL上没有形成可采用的排序增益”，而非“motif未测”或“motif生物学无效”。位置和结构注释清楚、且机制不同的新功能motif仍是可讨论假设，但不能重复已经完成的列与组配置。

### 12.3 微调已完成一个有限配置，下一步不能重复同配置

第十六轮A0已实际完成30随机＋30分组，原生pinball、MSE早停和有限全参数更新未改善随机排序。该结论只约束这一输入、损失、选择指标与预算，不能证明全部任务适配无效。原生MSE选择与Spearman主终点并不完全一致，但改变早停指标或训练目标会形成一个新方法，需要独立冻结后检验。

### 12.4 约0.51不是已知上限

同划分TabICL、XGB和原融合有较高预测秩相关。第十／十一轮三者共同困难样本占各自困难集合约76.50%／77.12%；TabICL与原融合预测秩相关约0.961。共享错误可解释简单融合收益有限，但由于误差含共同真值项，不能据此证明标签噪声。

当前标签只能追溯到输入表和参考说明，尚缺可逐行对应的GBSA生成协议、批次与同序列独立重复证据。不能据残差删除标签，也不能估算可靠噪声上限。覆盖变化、标签重复性和模型偏差尚未分离。
''')
add('来源：'+source('docs/项目记录/07_研究规划/FMN代理模型瓶颈诊断与下一轮研究建议_20261026.md','保存预测瓶颈诊断')+'。')

add('''
## 13. 调研、实现与证据配套工作

新数据后的研究同时建立了分阶段0.60目标、冻结构型和停止规则；构建了逐预测、精确划分、原始真值、特征身份、checkpoint、训练内选择与资源记录。正式确认与开发、技术合成测试、有限池回放、资源失败、关闭任务分别留档。

已完成52页FMN代理模型与迭代优化调研包，包含68条文献／方法记录、23条期刊指标记录、BibTeX、图示和ZIP。范围包括序列表征、结构特征、RNA预训练、代理适配、主动学习、批量选样、序列搜索、多保真及论文方法组织。部分期刊分区／指标字段仍需机构来源核验。文献结论不计入本项目模型性能。

已完成固定TabICL原生微调源码核对，区分普通fit建立上下文、推理视图集成、梯度适配与重新预训练；明确每个外层从同一原始权重开始，best恢复后在完整外训练重建上下文。该实现约束已用于第十六轮A0，后续应复用已完成实现与证据。
''')
add('资料入口：'+source('docs/调研/20261022_FMN代理模型与迭代优化/使用说明.txt','调研包索引')+'；'+source('docs/项目记录/07_研究规划/强代理模型适配与下一阶段定向调研_20261026.md','模型适配源码研究')+'。')

add('''
## 14. 未完成事项、已知问题与证据边界

| 事项 | 当前状态 | 对当前结论的影响 | 后续处理 |
|---|---|---|---|
| 3080Ti逐列结果 | 本地只有启动快照，未完整回收 | 无法给出4946列完整逐列正负结论 | 回收既有运行，不另建重复批 |
| 完整背景组删除 | 第十六轮精简范围外 | 组加项不等同组删项 | 保持未完成，只有明确问题才新立任务 |
| AF：选组后微调 | 资源未准入 | 不能判定科学效果 | 不由A0替代结论，不自动恢复 |
| TabPFN | 第十二轮关闭、有效预测0 | 效果未知 | 不作为失败模型，不自动续跑 |
| 第十五轮合成技术批 | 原生尝试2次耗尽、无更新 | 只构成技术失败记录 | 保留；当前科学判断用第十六轮A0 |
| NUPACK温度 | 30℃暂定 | 结构结论条件性成立 | 温度依据明确后另冻结，避免无目的敏感性矩阵 |
| GBSA单位与生成协议 | 说明未给完整信息 | 不改写成确定能量单位，不估计噪声上限 | 有现存资料时按序列逐行补证 |
| 数据覆盖 | 第一片段24类，频数不均、116/117相关 | 分组与随机差异不能归为单一因果 | 用受控标签量／覆盖实验区分 |
| 外部验证 | 无独立新序列标签验证 | 多种子不等于外部重复 | 与未来独立GBSA／实验批分别立项 |
| 0.60确认 | 尚无达到入口的候选 | 不进入算法选择或发布确认 | 不因0.51重复稳定而放宽门槛 |

第十二轮实现失败、第十五轮技术失败、第十六轮资源未准入，与完整开发的科学负结果属于不同身份。当前报告只在这里保留影响解释的实现原因：TabPFN配置容器语义比较阻断、原生可学习参数与固定RoPE验收口径、目标float32转换后的记录统计口径。它们不说明模型不适合GBSA，也不改变已关闭预算。

原始结构主批由合法的恢复来源与分片合并，参考补充另行冻结，合并后的预测审计均有原文件。汇总不再重跑这些已完成单元，不覆写历史失败或原冻结文件。完整数值表、分层与成本保留在配套表格和原始报告中。

## 15. 后续工作：哪些需要补，哪些不应重复

### 15.1 当前汇报不需要新训练才能成立

当前材料足以完整报告树模型重建、P12等价、TabICL收益、RankNet、RNA表示及第十六轮精简范围。最直接的证据缺口是既有3080逐列批的最终回收，而不是再次运行相同树模型、motif组格或原生微调。回收前继续把逐列部分标为不完整即可。

| 优先级 | 工作 | 是否新增数值实验 | 会回答什么 |
|---|---|---|---|
| P0 | 一次性回收3080既有运行的状态与完整已完成材料 | 否；不重启、不监控 | 逐列批是否完成、哪些列可辨识、原矩阵还缺什么 |
| P1 | 固定TabICL的标签量／覆盖学习曲线 | 是，独立方案 | 当前强模型是否仍随训练量增长，对未见片段的响应如何 |
| P2 | 对齐排序终点的适配选择机制 | 新研究，先准备方案 | MSE早停是否限制排序收益；不是重做A0 |
| 条件项 | 新功能motif | 只有明确新注释／机制才立项 | 是否补足既有目录未覆盖的功能表示 |
| 暂不投入 | 同配方树模型调参、固定等权叠加、重复RNA-FM／ERNIE读出、同A0配置 | 否 | 已有结果不足以支持重复 |
| 暂无资格 | 100种子0.60发布确认与算法搜索 | 否 | 现候选尚未达到入口 |

### 15.2 可直接交给Codex执行端的指令

两条完整指令位于[Codex执行端指令.md](Codex执行端指令.md)。第一条仅回收已授权后台任务，不产生新模型调用；第二条是独立的固定TabICL学习曲线研究草案，只有将其明确交给执行端后才执行。它不恢复旧失败批，也不扩展旧预算。P2目前只需设计，不建议与P1同时铺开新的损失／模型搜索。

学习曲线建议保持固定T0，复用第十六轮60外层，训练量100/200/400/800/1603；分组任务1603点使用该外层全部可用训练样本并记录实际数量。固定holdout内比较各训练量，以标签无关嵌套抽样控制样本变化，保留覆盖与距离。该实验不承诺0.60、不拟合样本量保证，也不构成算法阶段资格。

## 16. 文件、图表与来源索引

本目录的主文档包含研究解释、主要对比与全部63组随机排序结果；[原始表格与定义汇编.md](原始表格与定义汇编.md)保留第一至第十六轮原报告的全部Markdown表格，供提取分层、成本和门槛细节；tables目录提供机器可读数据，figures目录提供PNG和SVG。跨轮图只作并列展示，不把独立种子集合连接成改进曲线。
''')

from extend_comparison import extend
extend(globals())
from expand_methods import expand_methods
expand_methods(globals())

add(table(pd.DataFrame(FIGURE_RECORDS)))
add(f"**表{METHOD_EXPLANATION_COUNTS['tables']+1}解读。** document_number是正文中的连续图号，figure是PNG/SVG文件名。数据来源列用于回查已有结果；索引本身不增加独立实验或样本数。")
add('下列来源为当前汇总直接使用的材料；运行包的逐单元来源通过各轮报告与机读决定继续追溯。')
for rn,path in REPORTS.items():
 add(f'- 第{rn}轮：'+source(path,'逐轮完整报告'))

appendix=['# 新数据集研究原始表格与定义汇编','\n编制日期：2026-10-27。所有表格直接摘录对应原报告，保留原始精度、指标方向和评价范围；不同报告的种子集合及校正区间不合并。\n']
for rn,path in REPORTS.items():
 appendix.append(f'## 第{rn}轮：{Path(path).stem}\n\n来源：{link(path)}。')
 for j,(heading,block) in enumerate(extract_tables(path),1):
  appendix.append(f'### 表{rn}-{j}　{heading}\n\n{block}')
appendix.append('## 第十六轮全部分组排序增量\n\n'+table(spearman16[spearman16.phase=='group']))
appendix.append('## 第十六轮训练内选组频率\n\n'+table(csv('reports/rna_round16_24h_r1_20261027/selection_frequency.csv')))
appendix.append('## 第十六轮实际微调更新与best状态\n\n'+table(native))
for latest_path,latest_title in [
 ('docs/汇报/02_各轮实验/第十六轮/第十六轮RNA特征与TabICL适配_成本补正结题报告_20261027.md','当前成本与结题口径'),
 ('docs/汇报/03_专项比较/选样与标签量/固定TabICL标签量与覆盖学习曲线报告_20261027.md','已完成的固定TabICL学习曲线'),
 ('docs/汇报/02_各轮实验/第十六轮/第十六轮3080逐列批技术中止与证据回收_20261028.md','逐列批技术终态与部分范围')]:
 appendix.append(f'## {latest_title}\n\n来源：{link(latest_path)}。')
 for title,block in extract_tables(latest_path):
  appendix.append(f'### {title}\n\n{block}')
(OUT/'原始表格与定义汇编.md').write_text('\n\n'.join(appendix)+'\n',encoding='utf-8')

main='\n\n'.join(PARTS)+'\n'
(OUT/'技术附录_全部16轮与完整数据_20261028.md').write_text(main.replace('# FMN核糖开关新数据集启用后完整研究汇总','# FMN核糖开关研究技术附录：全部16轮与完整数据',1),encoding='utf-8')
pd.DataFrame(SOURCES).drop_duplicates().to_csv(DATA/'20_来源索引.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(FIGURE_RECORDS).to_csv(DATA/'21_图表来源.csv',index=False,encoding='utf-8-sig')
print(json.dumps({'main_characters':len(main),'main_lines':len(main.splitlines()),'figures':len(FIGURE_RECORDS),'source_reports':len(REPORTS),'csv_tables':len(list(DATA.glob('*.csv')))},ensure_ascii=False))
