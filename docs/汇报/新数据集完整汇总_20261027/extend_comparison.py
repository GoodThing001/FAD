"""Detailed library comparisons and method figures from saved observations."""
from collections import Counter
from math import comb, prod
import ast
import json
import re
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def extend(ctx):
    root, out = ctx['ROOT'], ctx['OUT']
    table, save, finish = ctx['table'], ctx['save_table'], ctx['finish']
    image, link, source = ctx['image'], ctx['link'], ctx['source']
    blue, orange, green, gray = ctx['BLUE'], ctx['ORANGE'], ctx['GREEN'], ctx['GRAY']
    old_path = 'data/archive/retired_20261021/proxy2000_v2/fad_proxy2000_v2_full.csv'
    new_path = 'data/latest_20261021/dataset.csv'
    old = pd.read_csv(root / old_path)
    new = pd.read_csv(root / new_path)
    old_code = 'scripts/reproduction/new_features.py'
    tree = ast.parse((root / old_code).read_text(encoding='utf-8'))
    old_ref = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(target, ast.Name) and target.id == 'WT_141'
                       for target in node.targets))
    new_ref = json.loads((root / 'data/latest_20261021/reference.json').read_text(encoding='utf-8'))['reference_sequence']
    audit_path = 'reports/dataset_refresh_20261021/coordinate_audit/coordinate_comparison.json'
    audit = json.loads((root / audit_path).read_text(encoding='utf-8'))
    libraries = [
        {'name': '旧141 nt', 'frame': old, 'ref': old_ref, 'blocks': [(30, 33), (89, 92), (127, 131)], 'color': orange},
        {'name': '新149 nt', 'frame': new, 'ref': new_ref, 'blocks': [(115, 119), (133, 139)], 'color': blue},
    ]
    stats, position_rows, block_rows, profiles = [], [], [], []
    for lib in libraries:
        frame, ref = lib['frame'], lib['ref']
        array = np.array([list(seq) for seq in frame.Sequence])
        positions = np.flatnonzero(np.any(array != array[0], axis=0))
        mutable = array[:, positions]
        ref_distance = np.sum(array != np.array(list(ref)), axis=1)
        pair_counts = np.zeros(len(positions) + 1, dtype=np.int64)
        for index in range(len(mutable) - 1):
            distance = np.sum(mutable[index + 1:] != mutable[index], axis=1)
            pair_counts += np.bincount(distance, minlength=len(positions) + 1)
        lib.update(array=array, positions=positions, ref_distance=ref_distance,
                   pair_counts=pair_counts)
        gc = frame.Sequence.map(lambda seq: sum(b in 'GC' for b in seq) / len(seq))
        base_alphabets = [len(set(array[:, p])) for p in positions]
        observed_blocks = []
        for start, end in lib['blocks']:
            counts = Counter(frame.Sequence.str[start - 1:end])
            observed_blocks.append(len(counts))
            block_rows.append([lib['name'], f'{start}–{end}', end - start + 1,
                               ref[start - 1:end], len(counts), 4 ** (end - start + 1),
                               len(counts) / 4 ** (end - start + 1) * 100,
                               min(counts.values()), max(counts.values())])
            for value, count in sorted(counts.items()):
                profiles.append([lib['name'], f'{start}–{end}', value, count,
                                 count / len(frame) * 100])
        for position in positions:
            counts = Counter(array[:, position])
            position_rows.append([lib['name'], int(position) + 1, ref[position],
                                  len(counts), *[counts.get(b, 0) for b in 'ACGU'],
                                  100 * (1 - counts.get(ref[position], 0) / len(frame))])
        measured_ref = frame.loc[frame.Sequence == ref].iloc[0]
        stats.append({
            '数据集': lib['name'], '条目数': len(frame), '唯一序列': frame.Sequence.nunique(),
            '长度': len(ref), '变化位点': len(positions), '固定骨架长度': len(ref) - len(positions),
            '参考GC百分比': sum(b in 'GC' for b in ref) / len(ref) * 100,
            '样本GC平均百分比': gc.mean() * 100, '样本GC标准差百分点': gc.std() * 100,
            '参考出现次数': int((frame.Sequence == ref).sum()),
            '参考GBSA表值': measured_ref.gbsa, '参考dock表值': measured_ref.dock,
            '相对参考平均变化位点数': ref_distance.mean(),
            '样本两两平均Hamming距离': np.dot(np.arange(len(pair_counts)), pair_counts) / pair_counts.sum(),
            '四碱基独立组合上限': 4 ** len(positions),
            '观测单点字母表笛卡尔积': prod(base_alphabets),
            '观测完整片段集合笛卡尔积': prod(observed_blocks),
        })
    stats = pd.DataFrame(stats)
    positions = pd.DataFrame(position_rows, columns=['数据集', '坐标', '参考碱基', '观测碱基种类', 'A计数', 'C计数', 'G计数', 'U计数', '不同于参考百分比'])
    blocks = pd.DataFrame(block_rows, columns=['数据集', '片段坐标', '长度', '参考片段', '实测片段种数', '独立四碱基理论数', '片段类型覆盖百分比', '最少样本数', '最多样本数'])
    profiles = pd.DataFrame(profiles, columns=['数据集', '片段坐标', '片段序列', '样本数', '样本百分比'])
    save(stats, '22_新旧数据与参考完整描述')
    save(positions, '23_25个变化坐标逐碱基计数')
    save(blocks, '24_新旧设计片段类型覆盖')
    save(profiles, '25_全部实测设计片段及频数')
    distributions = []
    for lib in libraries:
        for distance, count in sorted(Counter(lib['ref_distance']).items()):
            distributions.append([lib['name'], '相对各自参考', distance, count, count / len(lib['frame'])])
        for distance, count in enumerate(lib['pair_counts']):
            distributions.append([lib['name'], '样本内无序序列对', distance, count, count / lib['pair_counts'].sum()])
    save(pd.DataFrame(distributions, columns=['数据集', '距离类型', 'Hamming距离', '数量', '比例']), '26_参考距离与样本内两两距离')

    target_rows = []
    for field in ['gbsa', 'dock']:
        for lib in libraries:
            values = lib['frame'][field]
            target_rows.append([field, lib['name'], len(values), values.isna().sum(),
                                values.mean(), values.std(), values.min(), values.quantile(.25),
                                values.median(), values.quantile(.75), values.max()])
    targets = pd.DataFrame(target_rows, columns=['字段', '数据集', '行数', '缺失', '均值', '样本标准差', '最小', '25%分位', '中位', '75%分位', '最大'])
    save(targets, '27_新旧GBSA与dock分布')

    spaces = pd.DataFrame([
        ['旧', '13位点均独立允许ACGU', 4 ** 13, '数学上限；包括参考', 2000 / 4 ** 13 * 100],
        ['新', '12位点均独立允许ACGU', 4 ** 12, '数学上限；包括参考', 2004 / 4 ** 12 * 100],
        ['新', '仅允许各位点当前观测字母，仍任意组合', 3 ** 3 * 4 ** 9, '经验字母表假设，非已确认设计规则', 2004 / (3 ** 3 * 4 ** 9) * 100],
        ['新', '上项再要求116=117', 3 ** 2 * 4 ** 9, '将经验相关当约束的条件场景', 2004 / (3 ** 2 * 4 ** 9) * 100],
        ['新', '115–117限4种已见三联体，其余9位任意', 4 * 4 ** 9, '条件场景，非已经授权的候选域', 2004 / (4 * 4 ** 9) * 100],
        ['新', '第一片段限24种已见值，第二片段任意', 24 * 4 ** 7, '片段受限重组场景', 2004 / (24 * 4 ** 7) * 100],
        ['旧', '三片段各限当前已见集合后任意重组', 256 * 256 * 844, '不保证跨片段组合可行', 2000 / (256 * 256 * 844) * 100],
        ['新', '两片段各限当前已见集合后任意重组', 24 * 1885, '不保证跨片段组合可行', 2004 / (24 * 1885) * 100],
        ['旧', '当前已标注完整序列', 2000, '现有有限池；无新增序列', 100.0],
        ['新', '当前已标注完整序列', 2004, '现有有限池；无新增序列', 100.0],
    ], columns=['体系', '空间定义', '包括参考或现有记录的数量', '成立条件', '当前样本占该空间百分比'])
    save(spaces, '28_探索空间分层与计算条件')

    def reference_display(ref, mutable_blocks):
        mutable = {p for start, end in mutable_blocks for p in range(start, end + 1)}
        lines = []
        for start in range(0, len(ref), 50):
            stop = min(start + 50, len(ref))
            groups = ' '.join(ref[i:min(i + 10, stop)] for i in range(start, stop, 10))
            marker = ' '.join('^' if i + 1 in mutable else '.' for i in range(start, stop))
            lines.append(f'{start + 1:03d}–{stop:03d}  {groups}')
        return '\n'.join(lines)

    def masked_template(ref, mutable_blocks):
        chunks, cursor = [], 0
        for start, end in mutable_blocks:
            if cursor < start - 1:
                chunks.append(f'{cursor+1}–{start-1}: {ref[cursor:start-1]}')
            chunks.append(f'{start}–{end}: ' + 'N' * (end-start+1))
            cursor = end
        if cursor < len(ref):
            chunks.append(f'{cursor+1}–{len(ref)}: {ref[cursor:]}')
        return '\n'.join(chunks)

    # Native-coordinate reference drawing; row correspondence is not homology.
    fig, axes = plt.subplots(2, 1, figsize=(13.8, 6.9))
    base_colors = {'A': '#009E73', 'C': '#0072B2', 'G': '#D55E00', 'U': '#777777'}
    for ax, lib in zip(axes, libraries):
        ref = lib['ref']; mutable_set = set(lib['positions'])
        for offset, base in enumerate(ref):
            row, col = divmod(offset, 50)
            if offset in mutable_set:
                ax.add_patch(FancyBboxPatch((col-.43, -row-.33), .86, .66, boxstyle='round,pad=0.01', fc='#FCE5C8', ec='none'))
            ax.text(col, -row, base, ha='center', va='center', color=base_colors[base], fontsize=10, family='DejaVu Sans')
        for row in range(3):
            start = row*50+1; end = min((row+1)*50, len(ref))
            ax.text(-1.2, -row, f'{start:03d}–{end:03d}', ha='right', va='center', fontsize=9)
        ax.set_xlim(-7, 50); ax.set_ylim(-2.7, .7); ax.axis('off')
        ax.set_title(f"{lib['name']}参考；GC {sum(b in 'GC' for b in ref)/len(ref)*100:.2f}%", loc='left', fontsize=11)
    fig.suptitle('参考序列逐碱基展示：底色标出各自设计／变化位置（两面板不表示同源对齐）', fontsize=12)
    finish(fig, '13_reference_sequences', '新旧参考逐碱基展示', old_code+'; data/latest_20261021/reference.json')

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.4))
    for ax, lib in zip(axes, libraries):
        sub = positions[positions['数据集'] == lib['name']]
        counts = sub[['A计数','C计数','G计数','U计数']].to_numpy()
        freq = counts / len(lib['frame'])
        im = ax.imshow(freq, vmin=0, vmax=1, cmap='Blues', aspect='auto')
        ax.set_yticks(range(len(sub)), [f"{row['坐标']} ({row['参考碱基']})" for _,row in sub.iterrows()])
        ax.set_xticks(range(4), list('ACGU'))
        for row in range(len(sub)):
            for col in range(4):
                value = freq[row,col]
                label = f'{value*100:.2f}%' if 0 < value < .001 else f'{value*100:.1f}%'
                ax.text(col, row, label, ha='center', va='center', fontsize=8, color='white' if value>.55 else 'black')
        ax.set_title(lib['name']+'：纵轴括号内为参考碱基')
    fig.colorbar(im, ax=axes, fraction=.025, pad=.02, label='样本频率')
    # Shared colorbar is laid out explicitly to keep both heatmaps readable.
    fig.subplots_adjust(left=.1, right=.85, wspace=.36, top=.9, bottom=.1)
    for ext in ['png','svg']:
        fig.savefig(ctx['FIG']/f'14_mutation_base_frequency.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    ctx['FIGURE_RECORDS'].append({'figure':'14_mutation_base_frequency','title':'变化位点碱基频率','source':old_path+'; '+new_path})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for lib in libraries:
        counts = Counter(lib['ref_distance'])
        x = np.arange(14)
        axes[0].plot(x, [counts.get(i,0)/len(lib['frame']) for i in x], 'o-', color=lib['color'], label=lib['name'])
        pc = lib['pair_counts']
        axes[1].plot(np.arange(len(pc)), pc/pc.sum(), 'o-', color=lib['color'], label=lib['name'])
    for ax, title in zip(axes, ['相对各自参考的变化数', '数据集内无序序列对的差异数']):
        ax.set_title(title); ax.set_xlabel('Hamming距离（各自变化坐标）'); ax.set_ylabel('比例'); ax.legend(frameon=False)
    finish(fig, '15_sequence_distances', '新旧序列内部差异分布', old_path+'; '+new_path)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for ax, field in zip(axes, ['gbsa', 'dock']):
        for lib in libraries:
            values = lib['frame'][field]
            ax.hist(values, bins=35, density=True, alpha=.5, color=lib['color'], label=lib['name'])
        ax.set_title(field+'表值分布'); ax.set_xlabel('原表数值（协议／单位未统一校准）'); ax.set_ylabel('概率密度'); ax.legend(frameon=False)
    finish(fig, '16_label_distributions', '新旧标签分布', old_path+'; '+new_path)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(blocks))
    axes[0].bar(x, blocks['片段类型覆盖百分比'], color=[orange]*3+[blue]*2)
    axes[0].set_xticks(x, [f"{row['数据集']}\n{row['片段坐标']}" for _,row in blocks.iterrows()], fontsize=8)
    axes[0].set_ylabel('观测片段种数 / 4^片段长度（%）'); axes[0].set_ylim(0,110)
    for i,row in blocks.iterrows():
        axes[0].text(i, row['片段类型覆盖百分比']+2, f"{int(row['实测片段种数'])}/{int(row['独立四碱基理论数'])}", ha='center', fontsize=8)
    first = profiles[(profiles['数据集']=='新149 nt') & (profiles['片段坐标']=='115–119')].sort_values('样本数', ascending=False)
    axes[1].bar(range(len(first)), first['样本数'], color=blue)
    axes[1].set_xticks(range(len(first)), first['片段序列'], rotation=90, fontsize=7)
    axes[1].set_ylabel('样本数'); axes[1].set_title('新第一片段：仅24种，频数不均')
    finish(fig, '17_fragment_support', '片段类型覆盖与新第一片段频数', old_path+'; '+new_path)

    plot_spaces = spaces.iloc[[0,1,2,3,4,5,7,9]].iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y = np.arange(len(plot_spaces)); numbers=plot_spaces['包括参考或现有记录的数量']
    ax.barh(y, numbers, color=[blue]*7+[orange]); ax.set_xscale('log')
    ax.set_yticks(y, plot_spaces['体系']+'：'+plot_spaces['空间定义'], fontsize=8)
    for yi,num in zip(y,numbers): ax.text(num*1.10, yi, f'{int(num):,}', va='center', fontsize=8)
    ax.set_xlim(1e3,2e8); ax.set_xlabel('序列数量，对数坐标'); ax.set_title('探索空间随约束定义变化：经验条件不自动等于允许设计空间')
    finish(fig, '18_search_space', '探索空间分层', 'tables/28_探索空间分层与计算条件.csv')

    # Mechanism figures are downstream visual versions of the Mermaid sources below.
    def box(ax, x, y, w, h, text, color='#EAF3F8', size=10):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.018',fc=color,ec='#6C8190',lw=.9))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size)
    def arrow(ax, a, b, color='#566573'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.1,color=color))

    fig, ax=plt.subplots(figsize=(13,5.6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    box(ax,.02,.39,.18,.23,'相同149 nt序列\n12个设计位点\n同一外层训练／测试')
    box(ax,.28,.68,.25,.20,'树模型：当前训练集拟合\nXGB用P12、CAT用PE\nRF用PKE', '#FFF0DF')
    box(ax,.28,.11,.25,.23,'固定TabICL\n载入同一公开权重\n建立训练样本上下文')
    box(ax,.62,.66,.34,.23,'XGB / CatBoost / RF\n各输出预测 → 等权秩融合', '#FFF0DF')
    box(ax,.62,.10,.34,.26,'8个归一化／排列视图\n预测还原至GBSA尺度后平均\n固定T0不更新权重')
    arrow(ax,(.20,.55),(.28,.78));arrow(ax,(.20,.43),(.28,.23));arrow(ax,(.53,.78),(.62,.78));arrow(ax,(.53,.23),(.62,.23))
    ax.text(.62,.49,'同一测试行比较：\nSpearman、顶部召回、regret、成本',fontsize=11,ha='center',va='center')
    ax.set_title('树模型与固定TabICL：学习机制和输出规则的区别',fontsize=13)
    finish(fig,'19_tree_tabicl_mechanism','树模型与TabICL机制示意','第十轮配置、主文Mermaid源')

    fig, ax=plt.subplots(figsize=(12.5,5.2));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    box(ax,.03,.72,.28,.19,'共同外层划分\n随机：1603训练＋401测试')
    box(ax,.37,.72,.25,.19,'外层测试完全保留\n不选组、不选参数、不早停','#FDE9E4')
    box(ax,.03,.35,.28,.21,'外训练内部\n拟合／验证划分\n选择特征、参数或best epoch')
    box(ax,.41,.35,.24,.21,'冻结已选流程\n恢复best（若微调）')
    box(ax,.73,.35,.24,.21,'使用完整外训练\n重建最终预测上下文')
    box(ax,.73,.03,.24,.18,'对保留外测试预测一次\n保存逐条输出与成本')
    arrow(ax,(.31,.82),(.37,.82));arrow(ax,(.17,.72),(.17,.56));arrow(ax,(.31,.45),(.41,.45));arrow(ax,(.65,.45),(.73,.45));arrow(ax,(.85,.35),(.85,.21))
    ax.plot([.62,.99,.99],[.82,.82,.12],color='#566573',lw=1.1)
    arrow(ax,(.99,.12),(.97,.12))
    ax.text(.04,.11,'分组任务：第一片段整组留出；训练内验证也保持同类型隔离。',fontsize=10)
    ax.set_title('训练内选择与外层评价分离：选得好不等于外测试一定更好',fontsize=13)
    finish(fig,'20_nested_evaluation','训练内选择与外层评价','第十六轮formal_plan与冻结方案')

    fig, ax=plt.subplots(figsize=(13.5,6.4));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    rows=[(.70,'T0 固定对照','P12 → 当前训练上下文','无梯度更新 → 8视图预测',.515081),
          (.39,'TF 特征选择','P12＋最多3个训练内选中组','固定权重重建上下文 → 8视图',.500000),
          (.08,'A0 原生适配','P12 → pinball全参数更新','MSE选best → 完整训练D重建 → 8视图',.513333)]
    for y,label,prep,method,mean in rows:
        box(ax,.02,y,.15,.19,label,'#EAF3F8',11);box(ax,.22,y,.30,.19,prep,'#EFF6EB',10);box(ax,.57,y,.32,.19,method,'#FFF0DF',10)
        arrow(ax,(.17,y+.095),(.22,y+.095));arrow(ax,(.52,y+.095),(.57,y+.095));ax.text(.93,y+.095,f'{mean:.4f}',ha='center',va='center',fontsize=12)
    ax.text(.93,.95,'随机均值',ha='center',fontsize=10)
    ax.set_title('第十六轮三臂：输入、权重更新和模型选择分别控制',fontsize=13)
    finish(fig,'21_three_arm_design','T0、TF、A0三臂结构','第十六轮formal_plan及three_arm_per_seed.csv')

    # Same-split per-seed observations, not just batch means.
    arms=pd.read_csv(root/'reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    for ax,phase in zip(axes,['random','group']):
        p=arms[arms.phase==phase].pivot(index='seed',columns='unit',values='spearman')[['T0','TF','A0']]
        for row in p.to_numpy(): ax.plot(range(3),row,color='#bbbbbb',alpha=.35,lw=.6)
        for i,(arm,color) in enumerate([('T0',blue),('TF',orange),('A0',green)]):
            ax.scatter(np.repeat(i,len(p)),p[arm],s=13,color=color,alpha=.7)
            ax.plot([i-.14,i+.14],[p[arm].mean()]*2,color='black',lw=2)
        ax.set_xticks(range(3),['固定T0','选组TF','微调A0']);ax.set_ylabel('逐种子Spearman');ax.set_title(phase+'，n=30，灰线连接同一种子')
    finish(fig,'22_r16_paired_seeds','第十六轮逐种子三臂比较','reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv')

    contrasts = [
        ['第四轮 调参XGB','固定XGB',-.00170,-.00548,.00153,97.5],
        ['第四轮 替换融合','原融合',.00024,-.00052,.00101,97.5],
        ['第八轮 分组互作','原融合',-.0136,-.0214,-.0051,98.3333],
        ['第八轮 双片段核','原融合',.0002,-.0043,.0048,98.3333],
        ['第八轮 低秩互作','原融合',-.0283,-.0356,-.0206,98.3333],
        ['第十轮 TabICL','原融合',.01001455683756,.00628514823098,.013764415393,97.5],
        ['第十三轮 ERNIE＋P12','固定TabICL',-.006687,-.013518,.000014,97.5],
        ['第十四轮 RankNet','匹配MSE-MLP',.014146,.009257,.019063,97.5],
        ['第十四轮 RankNet','固定TabICL',-.054822,-.064092,-.046231,97.5],
    ]
    paired16=pd.read_csv(root/'reports/rna_round16_24h_r1_20261027/paired_summary.csv')
    for arm,label in [('TF','选组TF'),('A0','原生微调A0')]:
        row=paired16[(paired16.phase=='random')&(paired16.unit==arm)&(paired16.metric=='spearman')].iloc[0]
        contrasts.append(['第十六轮 '+label,'固定T0',row.mean_paired_delta,row.CI_lower,row.CI_upper,98.3333])
    contrasts=pd.DataFrame(contrasts,columns=['流程','同轮匹配对照','随机配对增益','区间下界','区间上界','区间置信水平百分比'])
    save(contrasts,'29_主要方法同轮配对收益')
    fig,ax=plt.subplots(figsize=(11,6.3))
    for i,row in contrasts.iterrows():
        color=green if row['区间下界']>0 else (orange if row['区间上界']<0 else gray)
        ax.errorbar(row['随机配对增益'],i,xerr=[[row['随机配对增益']-row['区间下界']],[row['区间上界']-row['随机配对增益']]],fmt='o',capsize=3,color=color)
    ax.set_yticks(range(len(contrasts)),contrasts['流程']+' − '+contrasts['同轮匹配对照'],fontsize=9);ax.invert_yaxis();ax.axvline(0,color=gray,lw=1);ax.set_xlabel('候选减该轮匹配对照的ΔSpearman');ax.set_title('主要方法的同轮配对结果：各轮区间按原校正口径，不能据此跨轮排名')
    finish(fig,'23_method_paired_effects','主要方法配对增益','原第四、八、十、十三、十四、十六轮报告')

    gain_rows=[]
    for arm in ['TF','A0']:
        sub=paired16[(paired16.phase=='random')&(paired16.unit==arm)]
        for metric in ['spearman','top10_recall','best10_regret']:
            row=sub[sub.metric==metric].iloc[0]
            sign=-1 if metric=='best10_regret' else 1
            gain_rows.append([arm,metric,sign*row.mean_paired_delta])
    gains=pd.DataFrame(gain_rows,columns=['arm','metric','gain'])
    save(gains,'30_第十六轮排序召回发现的方向统一收益')
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.8))
    for ax,metric,title in zip(axes,['spearman','top10_recall','best10_regret'],['整体排序收益Δρ','顶部召回收益Δrecall','最优候选发现收益（regret减少）']):
        sub=gains[gains.metric==metric];ax.bar(sub.arm,sub.gain,color=[orange,green]);ax.axhline(0,color=gray,lw=1);ax.set_title(title,fontsize=10)
        for i,v in enumerate(sub.gain):ax.annotate(f'{v:+.4f}',(i,v),ha='center',xytext=(0,5 if v>=0 else -14),textcoords='offset points',fontsize=9)
        ax.margins(y=.25)
    fig.suptitle('第十六轮同一批随机种子：三个目标可能有不同取舍，统一为正值有利',fontsize=11)
    finish(fig,'24_metric_tradeoffs','排序与顶部发现取舍','第十六轮paired_summary.csv')

    method_matrix=pd.DataFrame([
        ['树模型基线','P/PKWE/N组合','当前表上训练树','开发30后冻结100确认','0.4905，融合确认'],
        ['P12压缩','全长596列→48列','固定XGB保持不变','逐预测等价与100确认','精度相同，装配预测成本下降'],
        ['组选择/树调参','P12或少量互作','训练内有限选择','30随机＋30分组','未形成采用优势'],
        ['RNA-FM','完整序列输入，位点读出','冻结编码器＋训练内岭回归头','匹配随机编码器','未证实预训练增量价值'],
        ['固定TabICL','P12','公开权重固定，上下文随训练集建立','30随机＋30分组同轮配对','超过原融合，未100确认'],
        ['ERNIE B','P12＋66结构读出','冻结ERNIE和TabICL权重','机制对照＋同划分比较','未超过固定TabICL'],
        ['RankNet','P12','匹配MLP更新，训练目标变化','MSE-MLP与TabICL双对照','超过匹配MLP，低于TabICL'],
        ['TF选组','P12＋训练内最多3组','TabICL权重固定','60外层，两内折选组','0.5000，低于T0'],
        ['A0原生适配','P12','TabICL全参数更新，pinball/MSE选best','60外层，恢复best重建完整D','0.5133，未改善T0'],
    ],columns=['方法','输入如何改变','学习如何改变','怎么比较','得到什么'])
    save(method_matrix,'31_方法输入学习机制与评价总表')

    # Detailed additions are inserted next to their corresponding chapters.
    data_text=[]
    def d(text):data_text.append(textwrap.dedent(text).strip())
    d('''
    ### 2.1 初始／参考序列逐碱基比较

    旧参考取自历史实现固定的WT_141，新参考取自当前说明文档提取的reference.json。两条参考分别在各自数据表出现一次；旧参考在13变化位点之外与旧表全部样本一致，新参考在12设计位点之外与新表全部样本一致。这里比较的是各自体系的参考，不能把两条参考的GBSA差直接解释为亲和力或算法改进。
    ''')
    d('**旧参考，141 nt。**\n\n```text\n'+reference_display(old_ref,libraries[0]['blocks'])+'\n```')
    d('**新参考，149 nt。**\n\n```text\n'+reference_display(new_ref,libraries[1]['blocks'])+'\n```')
    d(image('13_reference_sequences','图13　新旧参考完整碱基序列；橙色底标出各自变化坐标'))
    d(table(stats[['数据集','长度','固定骨架长度','参考GC百分比','样本GC平均百分比','样本GC标准差百分点','参考出现次数','参考GBSA表值','参考dock表值']]))
    d('''
    旧参考GC含量53.90%，新参考57.72%。新序列长度增加8 nt，但骨架变化远超简单插入：旧固定骨架128位，新固定骨架137位；允许任意8个插入且屏蔽两套变化位点后，仍有至少51处固定碱基不一致。末端相似短词不构成唯一坐标映射。

    为明确“骨架＋可变区”的组成，下面将各自变化位置写成N。N代表该数据体系中需要由设计位点决定的字符，不代表实际样本包含未知碱基。每个区间均按自己的1-based坐标标记。
    ''')
    for lib in libraries:d(f"**{lib['name']}骨架模板**\n\n```text\n{masked_template(lib['ref'],lib['blocks'])}\n```")
    alignment_rows=[]
    for row in audit['aligner']['global']:
        alignment_rows.append([str(row['match_mismatch_gap_open_extend']),row['optimal_alignment_count'],row['identities'],row['mismatches'],row['gaps']])
    d('已有三组全局对齐记录如下。每组都有多条最优解，因此不指定一张确定的新旧位点对应表。下表是给定打分的对齐统计，不是唯一生物学同源性结论。')
    d(table(pd.DataFrame(alignment_rows,columns=['匹配/错配/开缺口/延伸参数','最优对齐条数','匹配字符','错配字符','缺口字符'])))
    d('''
    ### 2.2 突变位点：三块13位变为两块12位

    | 比较维度 | 旧体系 | 新体系 |
    |---|---|---|
    | 片段数量 | 3个 | 2个 |
    | 各片段长度 | 4＋4＋5 nt | 5＋7 nt |
    | 变化／设计坐标 | 30–33、89–92、127–131 | 115–119、133–139 |
    | 参考片段 | CCGG、UGGA、GAUGG | GCCGA、GAUGGGA |
    | 位点原始独热列 | 13×4=52 | 12×4=48 |
    | 全长原始独热列 | 141×4=564 | 149×4=596 |
    | 各位点实测字母表 | 13位均观测到ACGU | 115为AGU；116/117为ACU；其余9位为ACGU |
    | 实测关联 | 各位边际近似均衡，不能据此认定统计独立 | 116与117在每行相同；115–117仅4种三联体 |

    旧13个坐标在新表同编号处全部恒定：30–33为CACC、89–92为GACA、127–131为AGUCC。将旧13位掩码直接用于新表，会把所有样本编码为同一个向量。反过来，新12位坐标在旧表同编号处均恒定，也不能当作旧体系的新坐标。这个检查说明编号不能混用，不代表两套坐标已完成同源对齐。
    ''')
    d(table(positions))
    d(image('14_mutation_base_frequency','图14　旧13位与新12位逐碱基频率；每个坐标的ACGU比例完整展示'))
    d('''
    新第一片段参考GCCGA中的前三位GCC在表中仅有1条，其他样本主要为AAA、ACC、UUU。相对新参考的高变化数，部分来自参考三联体在当前样本中极少出现，不能直接等同为所有样本彼此都更分散。

    ### 2.3 数据集：字段、标签、覆盖与序列差异

    | 维度 | 旧归档标准表 | 新活动标准表 |
    |---|---|---|
    | 行数／唯一完整序列 | 2000／2000 | 2004／2004 |
    | 序列列Sequence | 141 nt | 149 nt |
    | 额外Full列 | 每行236 nt，属于旧上下文记录 | 无此列 |
    | GBSA与dock字段 | gbsa、dock | gbsa、dock，由原表MMGBSA、Docking Score映射 |
    | 其他表内字段 | MFE、Pre、Aft、Gap1/2/3、label | candidate_id、length |
    | 两表完整序列交集 | 0 | 0 |
    | 当前用途 | 只读迁移／描述证据 | 当前模型训练与评价 |

    “旧141 nt→新149 nt”比较的是Sequence列，不应将旧Full列236 nt当成旧代理模型的序列长度。旧表自带结构和组合标签字段不转移到新任务；当前结构特征按149 nt重新计算，训练目标始终是新表的独立gbsa。
    ''')
    d(table(targets))
    d(image('16_label_distributions','图16　新旧GBSA及dock数值分布；只作原表描述，不作统一校准后的性能比较'))
    d('旧GBSA范围为[−5.946300,109.082340]，新GBSA范围为[−70.951155,−26.756609]，数值区间不重叠。当前材料没有足以统一两表计算协议和尺度的证据，因此不能把新表数值更低写成新体系结合性能更好，也不把旧模型的截距、目标缩放和误差阈值搬到新表。')
    d(table(blocks))
    d(image('17_fragment_support','图17　各设计片段类型覆盖，以及新第一片段24种取值的样本频数'))
    d(table(stats[['数据集','相对参考平均变化位点数','样本两两平均Hamming距离']]))
    d(image('15_sequence_distances','图15　相对各自参考和数据集内部两两Hamming距离；两类距离回答不同问题'))
    d('每个无序序列对只计一次。两表变化位点数不同，表中的绝对Hamming距离是各自空间内的描述，不用于计算新旧序列间距离。新数据第一片段只有24种、第二片段1885种，是覆盖不均的直接证据；随机划分与片段分组评价因此有不同的泛化含义。')
    d('''
    ### 2.4 探索空间：数学上限、经验支持与有限候选池分开定义

    若每位独立允许ACGU，旧13位空间为4^13=67108864，新12位空间为4^12=16777216；均包括各自参考，非参考序列数分别再减1。在该纯组合假设下，新空间是旧空间的四分之一。当前样本覆盖率分别约0.002980%与0.011945%，两个覆盖率都很低。

    下表逐层引入条件。除已标注有限池外，其余是明确假设下的组合计数，不等于已经确认允许、可计算或可用于实验的候选集合。不能因为当前样本中没有某个碱基或组合，就永久禁止生成它；也不能因为组合可写出来，就认定具有合法结构或实验可行性。
    ''')
    d(table(spaces))
    d(image('18_search_space','图18　探索空间分层计数，对数轴；每一层都有明确假设'))
    d('''
    新体系的24×1885=45240是“两段各取当前已见片段后任意重组”的经验组合数。当前2004条只占约4.43%，尚有43236种组合没有表内标签；其中2004条已测并不说明其余全部可行。24×4^7=393216则允许第二片段产生未见7-mer，外推范围更大。它们与任意12位点空间16777216不是同一个问题。

    旧表三段完整片段支持的笛卡尔积为256×256×844=55312384。每个片段边际覆盖高，仍远非完整联合覆盖。新体系的第一片段仅覆盖24/1024种，第二片段覆盖1885/16384种；不能用2004比2000多4条来判断哪一体系覆盖更充分。

    对四碱基独立的单碱基替换，旧参考的一步邻居为13×3=39，新参考为12×3=36；含参考及两步以内邻居分别742与631。这只是Hamming邻域计数，加入碱基、片段或结构约束后会改变。

    ### 2.5 数据空间变化如何影响方法与结果解释

    | 变化 | 对建模的直接影响 | 已采用的处理 |
    |---|---|---|
    | 参考及固定骨架改变 | 旧位点语义、结构缓存和训练状态无法按编号继承 | 新数据隔离、重新提取149 nt特征 |
    | 13位／三片段变12位／两片段 | 输入维度、交互组合和生成邻域改变 | P12、E1/E2/Ec及双片段路线 |
    | 标签数值分布改变 | 旧目标归一化和绝对误差阈值不适用 | 每个当前训练部分独立建立目标处理 |
    | 第一片段只24种、位点相关 | 随机评价不充分覆盖未见片段泛化 | 第一片段整组留出、距离与覆盖分层 |
    | 数学空间远大于已标注表 | 候选预测不等于获得真实标签 | 有限池回放与新序列生成严格分开 |
    | 样本规模基本不变 | 不能把约0.49到约0.51的变化归因于数据量增加 | 新方法采用同轮、同划分配对比较 |
    ''')
    d('序列与表值来源：'+source(old_path,'旧归档只读表')+'；'+source(new_path,'当前活动表')+'；'+source(old_code,'旧参考固定定义')+'；'+source('data/latest_20261021/reference.json','新参考来源')+'；'+source(audit_path,'已有坐标／对齐审计')+'。新增统计是对既有表的描述性计算，没有模型训练或新标签。')

    method_text=textwrap.dedent('''
    ### 9.4 方法机制对比图与控制变量

    固定TabICL与树模型使用同一序列变化信息，但参数来源与学习方式不同。树模型在当前训练集上拟合分裂；固定TabICL载入同一公开权重，依据当前训练样本建立上下文。建立上下文会拟合训练内预处理，但不更新模型权重。原三树融合平均预测秩，TabICL八视图则在反变换到GBSA尺度后平均，两个聚合对象不同。

    ```mermaid
    flowchart LR
        accTitle: Tree and fixed TabICL comparison
        accDescr: The same sequences enter tree fitting with the frozen member features or a frozen TabICL context with P12. Tree rank fusion and TabICL view averaging are separate aggregation rules.
        sequence_input["相同序列与精确外层划分"] --> tree_fit["P12／PE／PKE拟合对应树成员"]
        sequence_input --> pretrained_context["P12建立固定TabICL训练上下文"]
        tree_fit --> rank_fusion["三个树成员预测秩等权聚合"]
        pretrained_context --> view_average["八视图预测反变换后平均"]
        rank_fusion --> paired_test["同一测试行配对评价"]
        view_average --> paired_test
    ```
    ''').strip()+'\n\n'+image('19_tree_tabicl_mechanism','图19　树模型与固定TabICL的机制示意，不是完整网络结构图')+'\n\n'+table(method_matrix)

    nesting=textwrap.dedent('''
    ### 3.1 用图说明训练内选择与外层测试的关系

    训练内验证回答“在当前训练数据里选哪个组、参数或epoch”；外测试回答“选好的流程遇到未参与选择的样本是否更好”。内层选择成功不保证外层提升。PCA、目标处理及特征常数过滤都在对应训练部分重新拟合，监督选择不使用外测试标签。

    ```mermaid
    flowchart LR
        accTitle: Nested selection and held-out evaluation
        accDescr: Outer training data support internal selection. The held-out test data are used only after the selected workflow is rebuilt on the outer training data.
        outer_split["共同外层训练／测试"] --> inner_train["训练部分内部拟合／验证"]
        outer_split --> heldout_test["保留外测试"]
        inner_train --> selected_flow["固定组、参数或best epoch"]
        selected_flow --> full_context["完整外训练重训或重建上下文"]
        full_context --> final_evaluation["外测试一次预测及评价"]
        heldout_test --> final_evaluation
    ```
    ''').strip()+'\n\n'+image('20_nested_evaluation','图20　训练内选择、完整外训练重建与保留测试的关系')

    arms_text=textwrap.dedent('''
    #### 11.5.1 三臂流程图：TF与A0究竟改变什么

    ```mermaid
    flowchart LR
        accTitle: Three controlled TabICL workflows
        accDescr: T0 keeps P12 and pretrained weights. TF adds training-selected feature groups without updating weights. A0 updates model weights on P12 and rebuilds the full training context after best restoration.
        shared_data["相同外层划分与初始权重"] --> t0["T0：P12＋固定上下文"]
        shared_data --> tf["TF：两内折选最多3组"]
        shared_data --> a0["A0：P12＋pinball梯度更新"]
        tf --> tf_context["固定权重重建上下文"]
        a0 --> best_checkpoint["训练内MSE选best并恢复"]
        best_checkpoint --> complete_d["完整外训练D重建上下文"]
        t0 --> shared_test["相同外测试与8视图"]
        tf_context --> shared_test
        complete_d --> shared_test
    ```
    ''').strip()+'\n\n'+image('21_three_arm_design','图21　三臂分别控制输入、权重更新与选择流程')+'\n\n'+image('22_r16_paired_seeds','图22　第十六轮逐种子结果；灰线表示同划分配对，黑短线为均值')

    effects_text='### 12.5 主要方法的配对收益总览\n\n下图每行只表示候选相对它自己所在轮次匹配对照的变化。各轮种子、参照和校正区间不同，不能据此给跨轮绝对模型排名。第十四轮RankNet相对匹配MLP的正增益，与它相对TabICL的负增益同时保留。\n\n'+table(contrasts)+'\n\n'+image('23_method_paired_effects','图23　主要方法的同轮随机排序配对增益；表内标明各行区间置信水平')+'\n\n'+image('24_metric_tradeoffs','图24　第十六轮排序、顶部召回和最优候选发现的取舍；均转换为正值有利')+'\n\nTF的regret均值改善并不抵消排序下降，A0的顶部召回略增也不代表整体流程超过T0；完整流程按既定多个终点和成本门槛判断。图24只展示均值方向，统计区间与阶段决定见第11章。'

    doc='\n\n'.join(ctx['PARTS'])
    doc=doc.replace('## 3. 评价方法与数值解释','\n\n'.join(data_text)+'\n\n## 3. 评价方法与数值解释',1)
    doc=doc.replace('## 4. 新数据启用后的工作总表',nesting+'\n\n## 4. 新数据启用后的工作总表',1)
    doc=doc.replace('## 10. 第十三至第十五轮：结构读出、排序目标与技术可行性',method_text+'\n\n## 10. 第十三至第十五轮：结构读出、排序目标与技术可行性',1)
    doc=doc.replace('### 11.6 完整成本、距离与独立验收',arms_text+'\n\n### 11.6 完整成本、距离与独立验收',1)
    doc=doc.replace('## 13. 调研、实现与证据配套工作',effects_text+'\n\n## 13. 调研、实现与证据配套工作',1)
    figure_entries = re.findall(r'!\[图(\d+)[^\]]*\]\(figures/([^/)]+)\.png\)',doc)
    figure_names = [name for _,name in figure_entries]
    number_map = {int(number): index+1 for index,(number,_) in enumerate(figure_entries)}
    doc = re.sub(r'图(\d+)', lambda match: '图'+str(number_map.get(int(match.group(1)),int(match.group(1)))),doc)
    records = {record['figure']: record for record in ctx['FIGURE_RECORDS']}
    ordered = []
    for index,name in enumerate(figure_names,1):
        record = dict(records[name]); record['document_number'] = index; ordered.append(record)
    ctx['FIGURE_RECORDS'][:] = ordered
    ctx['PARTS'][:]=[doc]
