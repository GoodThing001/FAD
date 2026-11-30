"""Reviewable candidate files and pre-label evaluation protocol."""
from collections import Counter,defaultdict
import numpy as np
from .common import ROOT,OUT,CFG,EVIDENCE,TAG,POSITIONS,BASES,read,write,table,sequence,candidate_id,distance

def export(d0,pool,pred,anchors,selection):
    reference=read(OUT/'prepared.json')['reference']['reference_sequence'];old_codes=list(d0)
    old_matrix=np.array([list(k) for k in old_codes]);seen_a={k[:5] for k in old_codes};seen_b={k[5:] for k in old_codes}
    mechanism=selection['mechanism'];families=selection['families'];owner=selection['owner']
    annotations=defaultdict(list);family_members=defaultdict(list)
    for row in mechanism: annotations[row['code']].append(row)
    for family in families:
        for b in family['backgrounds']+family['extra_backgrounds']:family_members[family['new_A']+b].append(family['family_id'])
    ranks={k:i for layer in ['R','G','M','C'] for i,k in enumerate(selection[layer],1)}
    all_rows=[]
    for order,k in enumerate(selection['selection_order'],1):
        ds=(old_matrix!=np.array(list(k))).sum(axis=1);nearest=old_codes[int(np.argmin(ds))]
        sources=list(pool.get(k,[]))+[{'operator':'mechanism_'+m['role'],'anchor_index':m['anchor_index'],'parent_id':m['parent_id'],'parent_code':m['parent_code']} for m in annotations[k]]
        if k in selection['R']: sources.append({'operator':'uniform_R_holdout'})
        if family_members[k]: sources.append({'operator':'coverage_family','family_ids':family_members[k]})
        parent_codes=sorted({s['parent_code'] for s in sources if 'parent_code' in s})
        parent_changes=[{'parent_code':p,'parent_id':d0[p]['candidate_id'],'positions':[POSITIONS[i] for i in range(12) if p[i]!=k[i]],'substitutions':[f'{p[i]}{POSITIONS[i]}{k[i]}' for i in range(12) if p[i]!=k[i]]} for p in parent_codes]
        row={'candidate_id':candidate_id(k),'sequence':sequence(k,reference),'code':k,'A':k[:5],'B':k[5:],'exclusive_layer':owner[k],
            'all_sources':sources,'parent_ids':[d0[p]['candidate_id'] for p in parent_codes],'anchor_indices':sorted({m['anchor_index'] for m in annotations[k]}),
            'family_ids':family_members[k],'changes_from_parents':parent_changes,'operators':sorted({s['operator'] for s in sources}),
            'nearest_D0_hamming':int(ds.min()),'distance_stratum':'1' if ds.min()==1 else '2' if ds.min()==2 else '>=3',
            'nearest_D0_id':d0[nearest]['candidate_id'],'A_seen_D0':k[:5] in seen_a,'B_seen_D0':k[5:] in seen_b,
            'pred_gbsa':pred[k],'layer_rank':ranks[k],'selection_order':order,'R_external_holdout':owner[k]=='R',
            'gbsa':'','protocol_id':'PENDING_PROTOCOL','measurement_status':'pending','QC':'','batch_id':TAG,
            'job_id':'','conformation_id':'','calculation_seed':''}
        all_rows.append(row)
    table(OUT/'candidates_1000.csv',all_rows)
    with (OUT/'candidates_1000.fasta').open('w',encoding='ascii') as f:
        for row in all_rows:f.write('>'+row['candidate_id']+'\n'+row['sequence']+'\n')
    rng=np.random.Generator(np.random.PCG64(2026103004));permutation=rng.permutation(1000)
    table(OUT/'measurement_order.csv',[{'measurement_order':i,'candidate_id':all_rows[int(j)]['candidate_id'],'sequence':all_rows[int(j)]['sequence'],
        'exclusive_layer':all_rows[int(j)]['exclusive_layer'],'R_external_holdout':all_rows[int(j)]['R_external_holdout'],'protocol_id':'PENDING_PROTOCOL','job_id':''} for i,j in enumerate(permutation,1)])
    table(OUT/'labels_return_template.csv',[{k:row[k] for k in ['batch_id','candidate_id','sequence','gbsa','measurement_status','protocol_id','QC','job_id','conformation_id','calculation_seed','R_external_holdout']} for row in all_rows])
    table(OUT/'anchors.csv',[dict(a,A=a['code'][:5],B=a['code'][5:],sequence=d0[a['code']]['sequence']) for a in anchors])
    def mapped(k):return d0[k]['candidate_id'] if k in d0 else candidate_id(k)
    table(OUT/'mechanism_neighborhoods.csv',[dict(row,member_id=mapped(row['code']),single_ids=[mapped(k) for k in row['single_codes']],
        exclusive_layer='D0' if row['code'] in d0 else owner[row['code']],sequence=sequence(row['code'],reference),gbsa=d0[row['code']]['gbsa'] if row['code'] in d0 else '') for row in mechanism])
    family_rows=[]
    for f in families:
        for n,b in enumerate(f['backgrounds']+f['extra_backgrounds'],1):
            k=f['new_A']+b;p=f['source_A']+b
            family_rows.append({'family_id':f['family_id'],'source_A':f['source_A'],'new_A':f['new_A'],'B':b,'background_index':n,'background_role':'base_three' if n<=3 else 'extra',
                'parent_id':d0[p]['candidate_id'],'parent_sequence':d0[p]['sequence'],'parent_gbsa':d0[p]['gbsa'],'candidate_id':candidate_id(k),'code':k,'sequence':sequence(k,reference),
                'exclusive_layer':owner[k],'initial_GM_member':k in f['initial_GM_members'],'alternative_source_As':f['alternative_sources'],'pred_gbsa':pred[k],'gbsa':'','protocol_id':'PENDING_PROTOCOL'})
    table(OUT/'coverage_families.csv',family_rows)
    table(OUT/'selection_order.csv',[{'selection_order':row['selection_order'],'candidate_id':row['candidate_id'],'code':row['code'],'exclusive_layer':row['exclusive_layer'],'layer_rank':row['layer_rank']} for row in all_rows])
    # Trace fields differ between coverage operators; use their union for a rectangular table.
    trace=selection['coverage_trace'];fields=list(dict.fromkeys(k for row in trace for k in row));table(OUT/'coverage_selection_trace.csv',trace,fields)
    table(OUT/'all_predictions.csv',[{'code':k,'candidate_id':mapped(k),'pred_gbsa':pred[k],'D0':k in d0,'P':k in pool,'R':k in selection['R']} for k in sorted(pred)])
    table(OUT/'pool_provenance.csv',[{'code':k,'candidate_id':candidate_id(k),'sequence':sequence(k,reference),'pred_gbsa':pred[k],'sources':pool[k],'source_count':len(pool[k])} for k in sorted(pool)])
    write(OUT/'source_accounting.json',{'exclusive_quotas':selection['quotas'],'mechanism_membership_rows':len(mechanism),'mechanism_unique_codes':len({r['code'] for r in mechanism}),
        'mechanism_ownership':dict(Counter('D0' if row['code'] in d0 else owner[row['code']] for row in mechanism)),
        'selected_unique_source_operators':dict(Counter(op for row in all_rows for op in row['operators'])),
        'pool_source_occurrences':dict(Counter(s['operator'] for ss in pool.values() for s in ss)),
        'family_count':len(families),'family_rows':len(family_rows),'family_new_A_count':len({f['new_A'] for f in families}),
        'distance_by_layer':{layer:dict(Counter(row['distance_stratum'] for row in all_rows if row['exclusive_layer']==layer)) for layer in ['R','G','M','C']},
        'A_seen_by_layer':{layer:sum(row['A_seen_D0'] for row in all_rows if row['exclusive_layer']==layer) for layer in ['R','G','M','C']},
        'predictions_by_layer':{layer:{'min':min(v),'median':float(np.median(v)),'mean':float(np.mean(v)),'max':max(v)} for layer in ['R','G','M','C'] if (v:=[row['pred_gbsa'] for row in all_rows if row['exclusive_layer']==layer])}})
    protocol='''# 一次性1000条候选标签返回评价协议

版本v1.0；当前状态：等待真实标签。协议为PENDING_PROTOCOL。

## 发现评价

主要指标为G400中QC有效且真实gbsa≤−59.3373785052318的条数及每100次提交命中数。计算失败计入提交分母，不填预测标签。辅助报告各层和全批的有效/失败数、有效标签命中率、真实最好值、真实最优10条均值、优于历史−70.9511551167234的数量和幅度。按冻结选择次序报告预算前缀，G预测前100与R100仅作同预算描述。有效数不足10则best-10缺失。不计算全Q regret或全Q top10%召回。

## 独立外测

R100不参与新模型训练、选模型、调参或失败替换。仅在新旧模型及其R预测冻结后，由独立评价流程揭示R标签。唯一主要预测比较为固定T(D0＋有效非R新标签)减固定T(D0)在同一有效R上的Spearman变化。模型参数、权重、P12、种子与预处理算法保持固定，新增标签按ID追加，R查询分块保持统一。本次交付尚不执行该训练或评价。

采用rankdata＋pearsonr；PCG64种子2026103005，10000次共同样本ID配对bootstrap，95% percentile描述区间。记录常数数组的无效次数，有效次数不足9500时区间标不稳定。MAE/RMSE及配对变化为辅助结果。报告R失败分布，结论限于有效子集。

## 覆盖和局部机制

A已见状态及最近12位点Hamming距离始终相对D0，固定1、2、≥3层。少于20有效标签的层不报告Spearman。覆盖按新A家族汇总，分别计算三背景变化及额外背景、缺失和批次信息；共享A或亲本的子代不作为独立背景重复。

δ_obs=0。完整36单点均不低于亲本且至少一个实测双点低于亲本，为该锚点观察性两步改善。存在更低单点则单步可改善，单点缺失则局部最优身份未决。逐双点计算ε=y_ij−y_i−y_j＋y_parent，分别判断单步局部最优、双点改善、负ε。每锚点报告定向与随机各两条的改善数、均值和最好值，五个案例分别保留。R机制成员须在外测冻结后补入描述表。未安排亲本复测。

## 协议与QC

真实提交前明确同口径MMGBSA协议、构象、批次和计算种子，使用项目经审计的协议绑定接口。protocol_id不得在返回标签后追溯改写，pass须有限真实gbsa，fail保留缺失gbsa与失败原因。当前文件仅用于审阅和后续填写；不提交测量平台，不运行GBSA、MD或湿实验。
'''
    (OUT/'evaluation_protocol.md').write_text(protocol,encoding='utf-8')
    return all_rows

def report():
    accounting=read(OUT/'source_accounting.json');prepared=read(OUT/'prepared.json');ledger=read(OUT/'call_ledger.json');audit=read(EVIDENCE/'independent_review.json');resource=read(OUT/'execution_resource_manifest.json')
    lines=['# 一次性1000条MMGBSA候选交付报告','',
        '状态：READY_FOR_REVIEW；主运行PARKED，等待真实标签。1000条149nt唯一新序列已按冻结v1.0选择并通过独立CPU复算。真实gbsa为空，协议为PENDING_PROTOCOL。','',
        '## 配额与有限池','', '|层|独占新序列|','|---|---:|']
    for layer in ['R','G','M','C']:lines.append(f"|{layer}|{accounting['exclusive_quotas'][layer]}|")
    lines+=['',f"机制节余{accounting['exclusive_quotas']['mechanism_savings']}条全部补入覆盖。P0为{prepared['counts']['P0_unique']}条，最终P为{read(OUT/'pool_counts.json')['P_unique']}条。G400为该完整有限池内按固定T排序的优选。",'',
        '## 五锚点与覆盖家族','', '|锚点|亲本ID|A|层级|预测单点间隙|实测gbsa|','|---|---|---|---:|---:|']
    for a in read(OUT/'anchors.json'):lines.append(f"|{a['anchor_index']}|{a['candidate_id']}|{a['code'][:5]}|{a['tier']}|{a['gap']:.6f}|{a['gbsa']:.8f}|")
    lines+=['',f"完整保留5×36单点及各2条定向、2条随机双点，共200条邻域关系。覆盖组织为{accounting['family_count']}个新A家族、{accounting['family_rows']}条背景关系；旧实测亲本与G/M跨层成员均列于映射表。",'',
        '## 候选预测与距离','', '|层|预测最小|预测中位数|预测均值|预测最大|D0距离1/2/≥3|已见A数|','|---|---:|---:|---:|---:|---|---:|']
    for layer,p in accounting['predictions_by_layer'].items():
        d=accounting['distance_by_layer'][layer]
        lines.append(f"|{layer}|{p['min']:.6f}|{p['median']:.6f}|{p['mean']:.6f}|{p['max']:.6f}|{d.get('1',0)}/{d.get('2',0)}/{d.get('>=3',0)}|{accounting['A_seen_by_layer'][layer]}|")
    lines+=['','## 推理身份、调用与费用','',
        '固定TabICLv2 2.2.0、原通用v2回归权重、P12全部48列、FP32、8视图、none/power、latin、outlier4和原生均值。D0按candidate_id排序，种子20261030；一个模型加载、一个训练上下文持续复用。','',
        f"累计加载尝试{ledger['model_loads_attempted']}次，上下文尝试{ledger['contexts_attempted']}次，预测尝试{ledger['predicts_attempted']}次，计费视图{ledger['views_charged']}。失败尝试{ledger['predicts_attempted']-ledger['predicts_completed']}次。",'',
        f"执行机器{resource['hostname']}，{resource['GPU_name']}；启动空闲显存{resource['free_GPU_GiB']:.3f} GiB，任务额度{resource['GPU_limit_GiB']:.3f} GiB，完整进程树RSS上限24 GiB，数值CPU线程上限2。",'',
        '模型逐块CPU、墙钟、CUDA事件和Torch显存峰值见model_stage_costs.json；完整进程树费用及采样资源峰值见process_costs.json。阶段费用为父级内部子集，不能重复相加。无测量作业费用，货币单价未提供。','',
        '## 独立复核与文件','',f"独立CPU复核状态：{audit['status']}；新增模型调用0。核对完整池来源、固定块、8视图聚合、训练统计、锚点、双点、G排序、覆盖逐步选择、配额和交付映射。",'',
        '- candidates_1000.csv / candidates_1000.fasta：候选与完整注释。','- measurement_order.csv：固定随机提交次序。','- anchors.csv / mechanism_neighborhoods.csv / coverage_families.csv：亲本、完整邻域及三背景关系。','- pool_provenance.csv / all_predictions.csv / blocks/：完整池来源、预测及块输入和8视图。','- evaluation_protocol.md / labels_return_template.csv：冻结评价与空白标签模板。','- call_ledger.json / execution_resource_manifest.json / process_costs.json：累计账与资源费用。','',
        '## 已知限制','',
        '预测值用于选择与描述，真实新增MMGBSA尚未返回。有限P内优选不能推出全空间最优。五锚点是有意富集的观察案例，历史亲本与新子代可能有批次和构象差异；本版没有亲本复测或重复性估计。R100用于广域外推评价，其估计精度受样本数和失败分布限制。一次混合批没有纯贪心1000条的真实反事实。NUPACK 30°C仍为暂定条件。',
        '']
    (OUT/'交付报告.md').write_text('\n'.join(lines),encoding='utf-8')
