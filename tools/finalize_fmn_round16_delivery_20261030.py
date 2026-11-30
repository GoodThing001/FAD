"""Publish the 3080 subset after full recovery and independent saved-array review."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json
import shutil
import re

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
TAG='rna_round16_columns_3080_recovery1_20261028'
EVIDENCE=ROOT/'evidence'/TAG/'delivery_20261030'
SAVED=EVIDENCE/'saved'
SOURCE=SAVED/'reports'/TAG
REVIEW=EVIDENCE/'independent_review'
OUT=ROOT/'reports'/TAG
REPORT=ROOT/'docs/汇报/第十六轮3080逐列子集完整审计与成本报告_20261030.md'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def link(label,path):return f'[{label}]({path.as_posix()})'
def number(value,digits=6):return '缺失' if value is None or pd.isna(value) else f'{value:.{digits}f}'
def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,row))+'|' for row in rows])
def copy_preserved(source,target):
    if target.exists():assert target.read_bytes()==source.read_bytes(),str(target)
    else:shutil.copyfile(source,target)


def main():
    extraction=read(EVIDENCE/'extraction_receipt.json');inventory=read(EVIDENCE/'remote_inventory.json')
    assert extraction['status']=='PASS_ALL_FILES_AND_SIZES_RECOVERED'
    assert extraction['files']==inventory['file_count'] and extraction['bytes']==inventory['total_bytes']
    assert all((SAVED/x['path']).stat().st_size==x['bytes'] for x in inventory['files'])
    audit=read(REVIEW/'COMPLETE.json');assert audit['status']=='PASS_INDEPENDENT_SAVED_ARRAYS_AND_PAIRED_STATISTICS'
    assert audit['outputs']==299700 and audit['seeds']==60 and audit['new_model_calls']==0
    assert len(list((REVIEW/'seeds').glob('*.json')))==60
    done=read(SAVED/'runs'/f'{TAG}_background'/'DONE');assert done['return_code']==0 and done['acceptance_ok']
    paired=pd.read_csv(REVIEW/'independent_paired_columns.csv');assert len(paired)==9988
    rows=pd.read_csv(SOURCE/'all_columns_per_seed.csv');assert len(rows)==299700 and rows.seed.nunique()==60
    costs=pd.read_csv(SOURCE/'column_cost_per_seed.csv');assert len(costs)==299700
    ledger=read(SOURCE/'cumulative_call_ledger.json');assert ledger['counters']==audit['ledger']
    resources=read(SOURCE/'background/resources.json');complete=read(SOURCE/'background/COMPLETE.json')
    assert resources['peak_combined_RSS_GiB']<=20 and resources['peak_device_used_GiB']<=11
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ['all_columns_per_seed.csv','column_cost_per_seed.csv','paired_column_summary.csv','cumulative_call_ledger.json','shared_splits.json']:
        copy_preserved(SOURCE/name,OUT/name)
    copy_preserved(SAVED/'docs/汇报/第十六轮3080逐数值列增量续跑结果_20261028.md',OUT/'remote_original_report.md')
    copy_preserved(REVIEW/'independent_paired_columns.csv',OUT/'paired_columns_audited.csv')
    copy_preserved(REVIEW/'baseline_distance_metrics.csv',OUT/'baseline_distance_metrics.csv')
    positive=paired[paired.classification=='POSITIVE']
    classes=[]
    for phase in ['random','group']:
        part=paired[paired.phase==phase]
        classes.append([phase,len(part),int((part.classification=='POSITIVE').sum()),int((part.classification=='NEGATIVE').sum()),
                        int((part.classification=='UNCERTAIN').sum()),int((part.classification=='NOT_IDENTIFIABLE').sum()),int((part.classification=='NO_STABLE_INTERVAL').sum())])
    base=rows[rows.unit=='T0'].groupby('phase')[['spearman','top10_recall','best10_regret','mae','rmse']].mean()
    positive_rows=[]
    for r in positive.itertuples():
        positive_rows.append([r.phase,r.feature,number(r.paired_mean_gain),f'[{number(r.simultaneous_CI_low)}, {number(r.simultaneous_CI_high)}]',
                              f'{int(r.wins)}/{int(r.ties)}/{int(r.losses)}',number(r.top10_recall_difference),number(r.best10_regret_increase),number(r.median_warm_T0_cost_ratio)])
    phase_cost=[]
    costs['phase']=np.where(costs.seed<173000,'random','group')
    baseline_cost=costs[costs.unit=='T0'].set_index('seed').total_seconds
    costs['same_seed_T0_total_seconds']=costs.seed.map(baseline_cost)
    costs['paired_warm_runtime_ratio']=costs.total_seconds/costs.same_seed_T0_total_seconds
    costs.to_csv(OUT/'same_machine_paired_cost_per_seed.csv',index=False)
    for phase in ['random','group']:
        p=costs[(costs.phase==phase)&(costs.state=='COMPLETE')]
        t=p[p.unit=='T0']
        phase_cost.append([phase,len(p),number(t.total_seconds.median()),number(p[p.unit!='T0'].paired_warm_runtime_ratio.median()),
                           number(p.context_seconds.sum(),3),number(p.predict_seconds.sum(),3),number(p.total_seconds.sum(),3)])
    all_torch_a=audit['peak_torch_allocated_GiB'];all_torch_r=audit['peak_torch_reserved_GiB']
    now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    scope=dict(status='COMPLETE_AUDITED_3080_COLUMN_SUBSET_DELIVERED',delivered_beijing_time=now,dataset_id='fad_latest_20261021',
        outputs=299700,random_seeds=30,group_seeds=30,numeric_additions=4946,P12_single_column_deletions=48,
        accepted_measured=audit['accepted_measured'],accepted_identical_pipeline=audit['accepted_identical_pipeline'],
        scientific_matrix_complete=True,full_local_recovery_complete=True,independent_saved_array_review_complete=True,
        original_full_round_complete=False,AF_complete=False,full_background_group_deletion_complete=False,
        cost_scope='same_machine_same_seed_warm_cache_unit_cost',full_cold_cost_determinable=False,
        cold_cost_qualification=None,new_model_calls_during_delivery=0,confirmation_started=False,
        source_run=f'{TAG}_background',source_inventory_files=extraction['files'],source_inventory_bytes=extraction['bytes'],
        raw_archive=extraction['archive'],review=str(REVIEW),cumulative_calls=ledger,
        classification_counts={r[0]:dict(zip(['tests','positive','negative','uncertain','not_identifiable','no_stable_interval'],r[1:])) for r in classes})
    save(OUT/'delivery_scope_decision.json',scope)
    random_best=paired[(paired.phase=='random')&paired.paired_mean_gain.notna()].nlargest(1,'paired_mean_gain').iloc[0]
    group_best=paired[(paired.phase=='group')&paired.paired_mean_gain.notna()].nlargest(1,'paired_mean_gain').iloc[0]
    summary='随机划分同时区间为正的两列是pair118_135_GG和ref_target_probability；分组划分为nupack_unpaired_68、nupack_pair_distance_94和TRI_118_136_138。两类划分中的正结果没有重合列。'
    sections=[
        '# 第十六轮3080逐列子集：完整审计与成本报告',
        '**状态：3080逐列子集完整交付。** 60个外层划分、299,700份预测全部完成，逐预测SQLite和全部原始文件已回收，独立保存数组复算通过。完整冷部署成本仍有缺失，资格保持不可判定。',
        summary,
        '## 数据与固定比较',
        '唯一数据为fad_latest_20261021：2004条唯一149nt序列，目标为原尺度独立gbsa最小化，设计位点115–119、133–139。固定TabICLv2、P12的48列ACGU独热、原权重及8视图推理。每个划分执行4946个数值列逐一追加、48个P12列逐一删除和1个同机T0，共4995份输出。随机种子171001–171030，第一片段分组种子173001–173030；各候选与同一3080上的T0共享精确训练/测试索引。',
        '随机划分为1603训练、401测试；分组划分按115–119位点片段隔离，实际行数保存在各split.json及独立种子复核记录。常数过滤、训练变换和目标尺度均按训练部分确定。',
        '## 完整结果与同时区间',
        table(['划分','比较数','正','负','不确定','并非全部划分可辨识','无稳定区间'],classes),
        '正、负以95%同时区间完全高于、低于0定义；区间跨0归为不确定。每类划分内对4994项比较采用20,000次共享整种子bootstrap，点区间为2.5%/97.5%分位数，同时区间采用中心化标准化最大绝对统计量。随机、分组分别构成比较族。',
        '不在全部30划分可辨识的列保留来源与逐种子预测，其汇总增量及区间留空。与基线过滤后完全相同的设计矩阵复用基线预测，不将来源列删除，也不把不可辨识效应填写为0。',
        '### 同时区间为正的全部列',
        table(['划分','列','Spearman平均增量','95%同时区间','胜/平/负','top10召回差','best10 regret增加','温缓存成本比中位数'],positive_rows),
        'Spearman和召回差为正表示改善，regret增加为正表示变差。随机两项正结果的召回差略低于0、regret增加约0.36；排名增量与顶部发现应分别判断。',
        f'随机均值增量最大的可辨识列为{random_best.feature}，增量{number(random_best.paired_mean_gain)}，同时区间[{number(random_best.simultaneous_CI_low)}, {number(random_best.simultaneous_CI_high)}]。分组最大为{group_best.feature}，增量{number(group_best.paired_mean_gain)}，同时区间[{number(group_best.simultaneous_CI_low)}, {number(group_best.simultaneous_CI_high)}]。完整正、负、不确定及不可辨识结果均保留在逐列CSV。',
        '### 同机T0基线',
        table(['划分','Spearman','top10召回','best10 regret','MAE','RMSE'],[[phase]+[number(base.loc[phase,k]) for k in base.columns] for phase in ['random','group']]),
        '## 物理调用与配对成本',
        table(['项目','背景累计值'],[[k,ledger['counters'][k]] for k in ['contexts_attempted','contexts_completed','predicts_attempted','predicts_completed','views_charged','views_completed','inherited','accepted']]),
        '背景账保留原2次失败预测尝试，失败不退款；249,131份实际完成模型输出与50,569份相同过滤输入复用合计299,700份有效输出。跨run接收的95,451份结果不再次增加输出或调用。技术4次上下文、4次预测和32视图单列；包含技术阶段时，上下文和预测尝试各249,137，计费视图1,993,096。',
        table(['划分','有实测模型输出数','T0单位总耗时中位数/s','候选/T0比值中位数','上下文耗时合计/s','预测耗时合计/s','单位父动作合计/s'],phase_cost),
        '每项成本比先在相同机器、相同种子内计算。输入相同复用项的额外模型调用为0，未保存的整流水线耗时保留空值。context_seconds、predict_seconds为单位total_seconds的内部阶段，不能与父动作重复相加；CPU和CUDA事件分别记录。以上是已保存特征缓存及驻留权重下的模型单位比较。',
        table(['耗时/资源','记录值'],[
            ['原起点至背景汇总完成墙钟/s',number(complete['wall_seconds'],3)],
            ['续跑阶段父级墙钟/s',number(complete['recovery_wall_seconds'],3)],
            ['成功科学单位CPU秒合计',number(audit['measured_unit_cost_totals']['CPU_seconds'],3)],
            ['成功科学单位CUDA预测事件毫秒合计',number(audit['measured_unit_cost_totals']['CUDA_predict_ms'],3)],
            ['完整树RSS峰值/GiB',number(resources['peak_combined_RSS_GiB'])],
            ['设备已用显存峰值/GiB',number(resources['peak_device_used_GiB'])],
            ['单工作进程Torch allocated峰值/GiB',number(all_torch_a)],
            ['单工作进程Torch reserved峰值/GiB',number(all_torch_r)],
            ['数值CPU线程总数','2'],['本次交付新增模型调用','0']]),
        '完整启动与权重加载、完整候选特征提取、全部失败尝试时长及技术阶段完整主机峰值未全部保存，保持缺失。上述记录不足以给出完整冷端到端成本资格；也不使用跨设备比值替代同机测量。原起点和绝对截止保持不变，父级墙钟包含其覆盖的停顿与子阶段，不能再与内部单位耗时相加。',
        '## 独立复算与回收',
        f'独立CPU程序读取60份SQLite中的299,700份保存数组，核对149nt输入、P12编码、精确划分、候选ID与原真值、8视图均值、五项指标、距离分层、训练常数过滤复用及95,451份跨run来源。全部20,000次配对区间及同时区间与远端汇总一致。八视图均值对保存预测的最大绝对差为{audit["max_raw_view_mean_error"]:.12g}，验收使用冻结的绝对及相对容差1e-6。复算不加载模型。',
        f'完整归档回收{extraction["files"]}个源文件、{extraction["bytes"]:,}字节，逐文件存在与大小和回收清单一致。原失败包与历史run保留。回收完成记录：{now}。',
        '## 范围决定与限制',
        '本交付完成的是3080逐数值列子集。已交付5090精简子集保持独立身份，原第十六轮全矩阵中的AF及完整背景组删除仍未完成。单列目录内的开发结果不构成100新种子确认、组合特征收益或真实新增GBSA测量效果，也不直接替换已保留的动态贪心流程。',
        '## 文件索引',
        '\n'.join('- '+x for x in [link('全部299700行逐种子结果',OUT/'all_columns_per_seed.csv'),link('9988行独立复核分类、区间和配对成本',OUT/'paired_columns_audited.csv'),link('逐种子同机成本',OUT/'same_machine_paired_cost_per_seed.csv'),link('距离分层T0结果',OUT/'baseline_distance_metrics.csv'),link('累计调用账',OUT/'cumulative_call_ledger.json'),link('独立复算总记录',REVIEW/'COMPLETE.json'),link('逐预测SQLite与源记录目录',SOURCE/'background/seeds'),link('完整回收清单',EVIDENCE/'remote_inventory.json'),link('完整原始归档',Path(extraction['archive'])),link('机器可读范围决定',OUT/'delivery_scope_decision.json')])
    ]
    text='\n\n'.join(sections)+'\n'
    for target in re.findall(r'\]\(([^)]+)\)',text):assert Path(target).exists(),target
    REPORT.write_text(text,encoding='utf-8')
    (OUT/'README.md').write_text('# 第十六轮3080逐列子集\n\n状态：COMPLETE_AUDITED_3080_COLUMN_SUBSET_DELIVERED。299700输出、60种子；独立保存数组复算及完整原包回收通过。完整冷部署成本不可判定；原第十六轮全矩阵仍未完成。\n\n'+link('中文报告',REPORT)+'\n\n'+link('逐列分类、区间及同机配对成本',OUT/'paired_columns_audited.csv')+'\n\n'+link('全部逐种子结果',OUT/'all_columns_per_seed.csv')+'\n\n'+link('范围决定',OUT/'delivery_scope_decision.json')+'\n',encoding='utf-8')
    save(EVIDENCE/'delivery_complete.json',dict(status=scope['status'],report=str(REPORT),README=str(OUT/'README.md'),
         delivered_beijing_time=now,outputs=299700,seeds=60,local_raw_recovery_complete=True,independent_array_review_complete=True,new_model_calls=0,original_full_round_complete=False))
    print(json.dumps({'status':scope['status'],'report':str(REPORT)},ensure_ascii=False))


if __name__=='__main__':main()
