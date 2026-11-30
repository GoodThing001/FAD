"""Render the corrected cost tables and closure report from saved summaries."""
from pathlib import Path
import json,shutil
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reports/rna_round16_cost_revision1_20261027'
BASE=ROOT/'evidence/rna_round16_24h_r1_20261027/delivery_20261027/reports/rna_round16_24h_r1_20261027'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def table(frame,columns):
    def cell(value):
        if pd.isna(value):return '未确定'
        if isinstance(value,float):return f'{value:.6f}'
        return str(value).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
      ['| '+' | '.join(cell(x) for x in row)+' |' for row in frame[columns].itertuples(index=False,name=None)])


def main():
    audit=read(OUT/'independent_recomputation.json');assert audit['status']=='PASS_SAVED_RECORD_COST_RECOMPUTATION'
    decision=read(OUT/'stage_decision.json');cost=pd.read_csv(OUT/'cold_cost_per_seed.csv');summary=pd.read_csv(OUT/'cost_summary.csv');search=pd.read_csv(OUT/'search_cost_by_seed.csv')
    endpoints=pd.read_csv(OUT/'end_to_end.csv');means=pd.read_csv(OUT/'unchanged_performance/three_arm_per_seed.csv').groupby(['phase','unit']).agg(n=('seed','count'),spearman=('spearman','mean'),top10_recall=('top10_recall','mean'),best10_regret=('best10_regret','mean')).reset_index()
    paired=pd.read_csv(OUT/'unchanged_performance/paired_summary.csv');primary=paired[paired.unit.isin(['TF','A0'])&(paired.metric=='spearman')]
    outcomes=[]
    for arm in ['TF','A0']:
        d=decision['candidate_decisions'][arm]
        outcomes.append({'流程':arm,'性能收益达标':d['performance_benefit_pass'],'冷成本达标':d['criteria_pass']['cold_cost'],
          '单条端到端达标':d['criteria_pass']['E2E_one'],'401条端到端达标':d['criteria_pass']['E2E_401'],
          '成本整体达标':d['cost_criteria_pass'],'综合晋级':d['composite_promotion_pass'],'确认资格':d['confirmation_eligible']})
    outcomes=pd.DataFrame(outcomes);outcomes.to_csv(OUT/'decision_summary.csv',index=False)
    gate={'status':'CLOSED_NO_PROMOTION_WITH_COST_LOWER_BOUND','cost_revision_independent_review_pass':True,
      'performance_outputs_complete':True,'predeclared_replays_pass':True,'cost_revision_records_complete':True,
      'full_TF_cost_determined':False,'TF_cold_gate_pass':False,'TF_median_ratio_known_lower_bound':decision['candidate_decisions']['TF']['cold_ratio_median_known_lower_bound'],
      'original_full_round_complete':False,'confirmation_eligible':False,'additional_model_calls':0,'original_completion_gate_not_rewritten':True,
      'interpretation':'closed on a failed necessary cost bound and failed performance gates; unknown full costs are not claimed complete'}
    write(OUT/'completion_gate.json',gate)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    a0=decision['candidate_decisions']['A0'];tf=decision['candidate_decisions']['TF'];bound=tf['cold_ratio_median_known_lower_bound'];old=tf['prior_reported_cold_ratio_median_incomplete_scope']
    ax=axes[0];ax.bar([0,1,2],[1.,old,a0['cold_ratio_median']],color=['#0072B2','#CCCCCC','#009E73'],width=.58)
    ax.bar(3,bound,width=.58,color='#E69F00',hatch='///',alpha=.75)
    ax.annotate('',xy=(3,bound+15),xytext=(3,bound+1),arrowprops={'arrowstyle':'->','color':'#9A5B00','lw':1.8})
    ax.axhline(50,color='#D55E00',ls='--',lw=1.2,label='50x gate')
    for j,value in enumerate([1.,old,a0['cold_ratio_median'],bound]):ax.text(j,value+2,('>=' if j==3 else '')+f'{value:.2f}',ha='center',fontsize=9)
    ax.set_xticks(range(4),['T0','TF prior\nincomplete','A0','TF revised\nlower bound']);ax.set_ylim(0,bound+30);ax.set_ylabel('Median per-seed cold cost / matched T0');ax.set_title('(a) Full workflow cost basis');ax.legend(loc='upper left',fontsize=8)
    ax=axes[1]
    for i,phase in enumerate(['random','group']):
        part=search[search.phase==phase].sort_values('seed');ax.scatter(range(i*30,(i+1)*30),part.known_search_model_seconds,s=16,alpha=.75,label=phase,color=['#0072B2','#E69F00'][i])
    ax.set_xlabel('Paired seed index');ax.set_ylabel('Omitted inner context + predict seconds');ax.set_title('(b) 106 recorded inner units per seed');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
    ax=axes[2];pivot=endpoints.groupby(['arm','n_query']).full_end_to_end_seconds.max().unstack().loc[['T0','TF','A0']]
    pivot.plot.bar(ax=ax,color=['#0072B2','#E69F00'],rot=0);ax.axhline(60,color='#D55E00',ls='--',label='60s gate');ax.set_ylabel('Maximum measured end-to-end seconds');ax.set_xlabel('Workflow');ax.set_title('(c) Saved deployment timings unchanged');ax.legend(title='Query rows',fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'corrected_cost_summary.png',dpi=200);fig.savefig(OUT/'corrected_cost_summary.pdf');fig.savefig(OUT/'corrected_cost_summary.svg');plt.close(fig)
    # Refresh the endpoint-only artifact from the unchanged source records.
    ax=pivot.plot.bar(figsize=(8,4),rot=0,color=['#0072B2','#E69F00']);ax.axhline(60,color='#D55E00',ls='--',label='60s gate');ax.set_ylabel('Maximum measured end-to-end seconds');ax.set_xlabel('Workflow');ax.legend(title='Query rows');ax.figure.tight_layout();ax.figure.savefig(OUT/'cold_end_to_end.png',dpi=180);plt.close(ax.figure)
    superseded=[
      {'original':'reports/rna_round16_24h_r1_20261027/cost/cold_cost_per_seed.csv','replacement':'cold_cost_per_seed.csv','scope':'TF full costs blank; known bounds include106 recorded inner units; T0/A0 unchanged'},
      {'original':'reports/rna_round16_24h_r1_20261027/stage_decision.json','replacement':'stage_decision.json','scope':'TF cost gate False; exact median missing; lower-bound median91.8264; promotion False'},
      {'original':'reports/rna_round16_24h_r1_20261027/completion_gate.json','replacement':'completion_gate.json','scope':'performance complete and closure separated from incomplete exact TF cold cost'},
      {'original':'docs/汇报/第十六轮RNA特征与TabICL适配_24小时精简实验报告_20261027.md','replacement':'docs/汇报/第十六轮RNA特征与TabICL适配_成本补正结题报告_20261027.md','scope':'revision report governs cost acceptance; historical report preserved'},
      {'original':'reports/rna_round16_24h_r1_20261027/cold_end_to_end.png','replacement':'cold_end_to_end.png','scope':'timings unchanged; combined revised cost figure distinguishes cold/search cost from deployment'},
      {'original':'reports/rna_round16_24h_r1_20261027/cost/complete.json','replacement':'completion_gate.json','scope':'18 timing cases completed does not imply complete TF standalone training cost'}]
    pd.DataFrame(superseded).to_csv(OUT/'superseded_cost_artifacts.csv',index=False)
    elapsed=read(OUT/'observed_batch_wall.json');native=read(OUT/'cumulative_call_ledger_preserved.json');physical=read(OUT/'shared_computation_ownership.json');main_phase=read(BASE/'development/fixed_matrix_completion.json')
    endpoint_summary=pivot.reset_index();endpoint_summary.columns=['流程','单条最大秒','401条最大秒']
    source='../'+'../reports/'+OUT.name+'/'
    text=f'''# 第十六轮RNA特征与TabICL适配：成本补正结题报告

状态：**CLOSED_NO_PROMOTION_WITH_COST_LOWER_BOUND**。

T0为固定TabICLv2＋P12；TF为训练内组级特征选择流程；A0为固定P12的原生有限微调流程。

固定P12的随机平均Spearman为0.515081；TF为0.500000，A0为0.513333，两项适配均未达到预定排序收益。TF的完整冷流程成本比只能确定下界：逐种子加入已保存的106个内折计算后，比值中位数至少为**{bound:.6f}倍**，已经超过50倍门槛。完整比值仍未完全确定；未记录的时间保持缺失。TF的401条新序列端到端最大耗时为86.009664秒，也未通过60秒门槛。A0在既有成本组件口径下通过成本条件，但未通过性能收益条件。两者均不晋级。

本报告与[独立修订目录]({source}README.md)为成本和结题解释的当前依据。原报告、预测、配置、源码、失败包、调用账和完成标记均保留。原24.178525倍是遗漏搜索费用的不完整口径，不能再用于成本达标结论。

## 同划分性能结果

30随机和30第一片段分组共11280个开发单位、预定24个固定流程复跑、6个零更新复核及6个原生重复均已完成并通过原独立验收。保存性能表逐字节保持不变。

{table(means,['phase','unit','n','spearman','top10_recall','best10_regret'])}

{table(primary,['phase','unit','mean_paired_delta','CI_lower','CI_upper','wins','ties','losses'])}

主要区间沿用98.3333%校正和原共同重采样，不重新选参数或改科学比较。全部组级正负结果、距离分层及选择频数见[未改动性能材料]({source}unchanged_performance/)。

## TF逐项成本补正

每个种子有两个内折；每折为P12基线加52个最小组，即53个上下文/预测单位，共106个。60个种子合计6360条，均为实际完成单元，逐条核对SQLite中的单位键、训练/验证索引、状态、上下文时间和预测时间，没有用估算填补。映射见[遗漏计算对应表]({source}TF_omitted_inner_units.csv)、[120个内折索引记录]({source}TF_inner_split_records.json)和[逐种子搜索费用]({source}search_cost_by_seed.csv)。

对种子s，已知搜索时间为各内折单位的context_seconds与prediction_seconds之和L_s；原不完整TF冷费用为C_old,s，原同划分T0费用为C_T,s。本次保留的已知费用下界为C_old,s＋L_s，先计算(C_old,s＋L_s)/C_T,s，再取种子中位数。该值不是先分别求费用中位数后相除。

{table(summary,['phase','seeds','prior_median_ratio_incomplete','corrected_full_median_ratio','median_known_ratio_lower_bound','median_omitted_search_seconds'])}

修订[逐种子冷费用表]({source}cold_cost_per_seed.csv)中，TF的cold_total_seconds和cold_ratio_to_T0均为空；下界使用独立字段，旧数值标为INCOMPLETE_SCOPE_DO_NOT_USE_FOR_DECISIONS。T0和A0无FSEL依赖，其原组件费用及比值保持不变。

完整FSEL流程还依赖所有候选组的冷特征准备及选组、切片、日志和持久化开销。已有上游全表构造37.573476秒记录，但它与原已计入的特征构造存在包含或重叠关系，不把它机械相加来制造一个精确总数。本次没有重新提取特征或补做计时；完整TF费用及最终比值因此仍留空。[缺失计时登记]({source}missing_timing_register.json)列明边界。即使只看已经恢复的费用下界，成本门槛也已失败。

![修订成本与端到端计时]({source}corrected_cost_summary.png)

图中TF箭头表示下界，不表示精确点估计或置信区间；灰柱仅保留原不完整口径作为对照。单条及401条端到端计时使用原保存数据，未新增预测。

## 冷流程、缓存与共享依赖

独立部署TF时，训练内选组仍须执行一次，即使最终没有选中附加组，也不能将已经进行的搜索算成免费。完整特征缓存和原始权重驻留仅消除相应准备开销，不自动消除当前训练集的106个内折评估。[缓存场景下界]({source}cached_workflow_lower_bounds.csv)单列可恢复的模型费用，完整缓存流程费用依然留空。

整批物理账按实际事件计一次：6360个内折单位的已知计时组件合计{physical['known_inner_component_seconds_sum']:.6f}秒，已经包含在主批执行中，不能再加到主批墙钟。60个同配方复用项和9个TF回退P12项没有新增模型调用，增量模型费用为有明确来源的结构性零；其原始计时字段不以0填补。独立TF部署则按其实际依赖计入一次最终P12上下文和预测。[物理单元账]({source}batch_physical_unit_accounting.csv)、[复用来源]({source}cache_reuse_accounting.csv)和[共享所有权]({source}shared_computation_ownership.json)可逐项追溯。

AF在资源准入阶段停止，没有正式AF开发输出，也没有可补正的已测AF完整冷费用或成本通过结论。其费用为缺失，不能归入科学负结果。若独立部署AF，同样需要106个内折选组；若TF与AF共用同一外训练划分的选择结果，整批只发生一次物理FSEL，不能重复计6360次。最大AF宽度的合成技术调用保留在技术历史账，不当作正式AF开发。[依赖检查表]({source}workflow_dependency_review.csv)。

## 独立复跑、硬件与墙钟

主批双5090矩阵墙钟为{main_phase['wall_seconds']:.6f}秒，两个模型进程累计驻留墙钟为{main_phase['model_process_wall_seconds']:.6f}秒；二者含义不同。runner从{elapsed['runner_start_BJT']}至{elapsed['runner_end_BJT']}，实际经过{elapsed['elapsed_wall_seconds']:.6f}秒，约{elapsed['elapsed_wall_seconds']/3600:.3f}小时，不能由并行任务耗时直接相加替代。

预定独立复跑阶段墙钟276.609112秒、完整子进程CPU274.021768秒，独立列账，不摊入候选部署费用。成本计量阶段墙钟5276.863406秒、完整子进程CPU5285.242307秒，已经包含局部/参考结构资产与18个端到端计时，不再把组件重复加到阶段总量。[阶段费用]({source}batch_stage_costs.csv)及[实际批次墙钟]({source}observed_batch_wall.json)。

{table(endpoint_summary,['流程','单条最大秒','401条最大秒'])}

3080逐列批仍在运行，其Windows/PyTorch环境、显存与主机记录单列在[其他硬件快照]({source}other_hardware_costs.json)。不把5090秒数转作3080成本，不合并两个服务器的并行时间；旧3080技术主机峰值无法追溯，仍为空。该后台逐列批不使用FSEL，因此不受本次106内折遗漏影响。

## 收益、成本和晋级分别判定

{table(outcomes,list(outcomes.columns))}

性能门槛包括冻结的排序、顶部发现与片段外推约束。TF冷成本下界已超过50倍，且401条端到端超限；A0成本达标不弥补排序收益不足。完整TF费用未知不妨碍判定已经失败的必要成本条件。结题保留固定P12研究强对照，不启动100种子确认。原始全轮仍有未完成的列级、完整背景删除及AF范围，不标为全轮完整完成。

原runner的FAILED/return_code4及其原完成标记保持原样；数值单元没有因此被改成技术失败。修订[阶段决定]({source}stage_decision.json)和[结题状态]({source}completion_gate.json)将“性能材料完整”“精确完整费用未确定”“依据已知下界成本失败”“综合不晋级”分别记录。

## 独立复算与历史账

独立程序只读取原SQLite、保存计时、原指标和搜索记录，以Python Decimal重新求和和逐种子比值；6360条全部对应，获得同一中位数下界91.82638173818598。性能表、配对表及端到端计时文件逐字节一致。复算状态为PASS_SAVED_RECORD_COST_RECOMPUTATION，表示本次保存记录补正通过，不表示完整冷费用已被补测。[独立复算]({source}independent_recomputation.json)、[独立逐种子明细]({source}independent_per_seed_recomputation.csv)。

原生开发加预定复跑共66次调用、{native['native_total_60plus6']['attempts']['optimizer_updates']}次优化器调用；既有技术失败、原批/续跑尝试、先前接收的预测及第十五轮账目都保留于[累计原账]({source}cumulative_call_ledger_preserved.json)，不重置或混算。补正新增训练、上下文、预测、特征提取及计时实验均为0，未修改监控设置。

## 适用范围

结果针对当前2004条149nt数据和固定协议；同表重复划分不是独立外部验证。NUPACK30°C仍为暂定条件。完整TF费用缺少的非重叠计时没有被估算替代，旧24.18倍不用于新结论。完整原包继续保存在远端及独立本地回收目录，本报告不改变其历史记录。
'''
    target=ROOT/'docs/汇报/第十六轮RNA特征与TabICL适配_成本补正结题报告_20261027.md';assert not target.exists();target.write_text(text,encoding='utf-8')
    index=f'''# 第十六轮成本补正交付

状态：CLOSED_NO_PROMOTION_WITH_COST_LOWER_BOUND。TF精确完整费用未确定；已知逐种子比值中位数下界91.826382倍，50倍成本门槛失败。性能、预测、科学比较及历史调用不变。

- [修订报告](../../docs/汇报/{target.name})
- [逐种子冷费用](cold_cost_per_seed.csv)
- [6360条遗漏计算对应](TF_omitted_inner_units.csv)
- [训练内索引](TF_inner_split_records.json)
- [逐种子搜索费用](search_cost_by_seed.csv)
- [缓存复用](cached_workflow_lower_bounds.csv)
- [物理单元与共享所有权](shared_computation_ownership.json)
- [AF及其他流程检查](workflow_dependency_review.csv)
- [独立复算](independent_recomputation.json)
- [阶段决定](stage_decision.json)
- [结题状态](completion_gate.json)
- [受影响原件与替代项](superseded_cost_artifacts.csv)

CSV空白与JSON null均为未确定；结构性零只用于有来源的未新增模型执行。费用下界不表示精确完整费用；相加的单元耗时不表示并行批次墙钟。新增模型、特征和计时实验调用均为0。
'''
    (OUT/'README.md').write_text(index,encoding='utf-8')
    write(OUT/'report_artifact.json',{'path':target.relative_to(ROOT).as_posix(),'status':gate['status'],'full_TF_cost_determined':False,'independent_recompute_pass':True,'monitor_settings_modified':False})
    print(json.dumps({'report':str(target),'directory':str(OUT),'status':gate['status']},ensure_ascii=False))


if __name__=='__main__':main()
