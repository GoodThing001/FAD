"""Summarize the frozen matrices, decision, unlabelled lists and cost scopes."""
import collections
import zipfile
from .common import OUT,CFG,read,write,table,rows,TAG

def finalize():
    development=read(OUT/'development_decision.json');confirmation=read(OUT/'confirmation_decision.json');ledger=read(OUT/'call_ledger.json')
    groups=collections.defaultdict(list)
    for stage in ['development','confirmation']:
        for row in rows(OUT/(stage+'_metrics.csv')):groups[(stage,row['phase'],row['initial_size'],row['method'])].append(row)
    summaries=[]
    for (stage,phase,size,method),records in groups.items():
        summaries.append({'stage':stage,'phase':phase,'initial_size':size,'method':method,'seeds':len(records),
              **{metric:sum(float(r[metric]) for r in records)/len(records) for metric in ['spearman','mae','rmse','learning_increment']}})
    table(OUT/'matrix_summary.csv',summaries)
    comparisons=[]
    for name,value in confirmation['paired_comparisons'].items():comparisons.append(dict(comparison=name,**value))
    if comparisons:table(OUT/'confirmation_paired_results.csv',comparisons)
    lines=['# 预测增益优先1000条候选v2交付','',
       '状态：READY_FOR_REVIEW；主运行PARKED，真实gbsa为空，协议PENDING_PROTOCOL。', '',
       f'开发唯一候选S：{development["selected_S"]}。确认通过：{confirmation["confirmation_passed"]}。主名单实际采用：{confirmation["adopted_method"]}。',
       '开发完成30种子×两类划分×三预算×五方法，共900个新增后评价单元；确认按冻结的唯一S与R/G去重后的实际方法执行。','',
       '## 确认主终点','',
       f'分组L400＋900，S−R：{confirmation["primary_group_L400"]}。',
       f'随机L400＋900非劣：{confirmation["random_L400_noninferiority"]}。','',
       '主要优效与随机非劣共同判定；未通过时使用Q域均匀随机900条，不依据确认结果改选第二名。', '',
       '## 候选与独立复核','',
       'main/为原R100＋900条训练候选。family_control_NOT_FOR_MEASUREMENT/为174条完整家族＋726条同规则候选＋同一R100，仅作无标签诊断，禁止作为第二份测量任务。',
       '开发、确认的保存数组、原始八视图、训练排序、OOF元数据、完整批次揭示以及逐步几何选样均由独立CPU程序复算；使用独立惰性贪心实现核对全部选择。',
       '名单比较见unlabelled_list_comparison.csv与list_overlap.json；未测名单不比较真实训练增益。','',
       '## 调用与费用','',f'累计实际账：{ledger}。',f'完整执行树费用与范围：{read(OUT/"process_tree_costs.json")}。',
       '权重加载、上下文、逐块预测、风险器、CPU选样及审计各有保存记录。物理调用与逻辑复用分别保存；嵌套费用不相加。货币单价未提供，金额保持缺失。','',
       '## 适用范围','',
       '所有回放来自当前2004条旧表；分组测试检验旧表中未查询A的外推，不直接证明全Q上的训练收益，也不等价于2004条训练后再增加900条真实新标签。重复划分不是独立外部数据集。',
       'P2采用近邻池、Q随机和全A分层来源；UQ8192为独立无标签目标参考，对Q目标的近似及旧表到Q的迁移需由未来R100评价。',
       '新旧标签计算口径、单位、构象聚合、QC及重算规则仍待测量团队确认。v2有独立批次与协议身份，不继承v1绑定；真实测量提交、真实标签接收和R揭示均为0。']
    (OUT/'中文交付报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    receipt={'status':'READY_FOR_REVIEW','marker':'PARKED','batch_id':TAG,'protocol_id':'PENDING_PROTOCOL','development_S':development['selected_S'],
          'confirmation_passed':confirmation['confirmation_passed'],'adopted_method':confirmation['adopted_method'],'ledger':ledger,
          'main_candidates':1000,'R100_preserved':True,'real_measurement_submissions':0,'real_labels_received':0,'R_revealed':False,
          'independent_audits':{stage:read(OUT/(stage+'_independent_audit.json')) for stage in ['development','confirmation','candidates']}}
    write(OUT/'delivery_receipt.json',receipt)
    with zipfile.ZipFile(OUT/'预测增益优先1000条候选v2_审阅包.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for folder in ['main','family_control_NOT_FOR_MEASUREMENT']:
            for path in (OUT/folder).rglob('*'):
                if path.is_file():archive.write(path,path.relative_to(OUT))
        for name in ['中文交付报告.md','delivery_receipt.json','matrix_summary.csv','unlabelled_list_comparison.csv','list_overlap.json','development_decision.json','confirmation_decision.json','call_ledger.json','process_tree_costs.json','development_independent_audit.json','confirmation_independent_audit.json','candidates_independent_audit.json']:
            archive.write(OUT/name,name)
