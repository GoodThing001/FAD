"""Assemble the reviewed delivery without replacing the remote raw package."""
from pathlib import Path
import json,shutil,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];TAG='bo_pool_kb_fixed_20261028';OUT=ROOT/'reports'/TAG
SOURCE=ROOT/'evidence'/TAG/'remote_archive_delivery_20261028/reports'/TAG
OLD=ROOT/'evidence/bo_pool_refresh_20261028/remote_archive_delivery_20261028/reports/bo_pool_refresh_20261028'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def md(df):
    d=df.copy()
    for c in d:
        if pd.api.types.is_float_dtype(d[c]):d[c]=d[c].map(lambda v:'—' if pd.isna(v) else f'{v:.6f}')
    return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in d.itertuples(index=False,name=None))

def main():
    assert read(OUT/'independent_local_review/independent_review.json')['status']=='PASS_COMPLETE_SAVED_RECORD_RECONSTRUCTION'
    assert read(SOURCE/'stage_decision.json')['science_matrix_complete']
    for f in SOURCE.iterdir():
        if not f.is_file():continue
        dest=OUT/f.name
        if dest.exists():
            if f.suffix=='.json':assert read(f)==read(dest),(f,dest)
            else:assert f.read_bytes()==dest.read_bytes(),(f,dest)
        else:shutil.copyfile(f,dest)
    actions=pd.read_csv(OUT/'physical_actions.csv');stand=pd.read_csv(OUT/'standalone_cost_per_seed.csv');ledger=read(OUT/'call_ledger.json')
    life=read(OUT/'model_lifetime_resources.json');stage=read(OUT/'model_stage_cost.json');audit=read(OUT/'cost_accounting_audit.json')
    process=[]
    for name,wall,base in [('original',audit['original_GPU_process_seconds'],OLD),('replacement',stage['wall_seconds'],SOURCE)]:
        rows=actions[actions.execution_phase==name];runtime=read(base/'runtime_startup.json')
        primary=float(rows.wall_seconds.sum());assert primary<=wall
        process.append({'execution_phase':name,'hardware':'RTX5090_GPU0','full_model_process_wall_seconds':wall,
          'disjoint_primary_action_seconds':primary,'unallocated_in_process_overhead_seconds':wall-primary,
          'runtime_setup_seconds_included_in_overhead':runtime['runtime_setup_wall_seconds'],
          'weight_load_seconds_included_in_runtime_setup':runtime['weight_load_seconds'],
          'full_model_process_CPU_seconds':None if name=='original' else life['CPU_user_seconds']+life['CPU_system_seconds'],
          'supervisor_plus_model_CPU_seconds':None if name=='original' else stage['CPU_lifecycle_seconds'],
          'CPU_supervisor_scope':None if name=='original' else stage['CPU_scope'],
          'sampled_full_GPU_process_peak_GiB':read(OLD/'model_stage_cost.json').get('peak_GPU_process_NVML_GiB') if name=='original' else stage['peak_GPU_process_GiB'],
          'GPU_process_peak_scope':'sampled whole process; intersample transient not measured',
          'Torch_allocator_peak_allocated_GiB':None if name=='original' else life['Torch_peak_allocated_GiB'],
          'Torch_allocator_peak_reserved_GiB':None if name=='original' else life['Torch_peak_reserved_GiB']})
    pd.DataFrame(process).to_csv(OUT/'process_cost_closure.csv',index=False)
    actions.groupby(['execution_phase','seed','role','kind'],dropna=False)[['wall_seconds','CPU_seconds']].sum().reset_index().to_csv(OUT/'physical_cost_per_seed.csv',index=False)
    full=[]
    for row in stand.to_dict('records'):
        seed=row['seed'];arm=row['arm'];phase='replacement' if arm=='K' else 'original'
        ac=actions[(actions.seed==seed)&(actions.arm_or_dependency==arm)&(actions.execution_phase==phase)]
        if arm=='K':
            row['KB_temporary_full_action_seconds']=float(ac[ac.kind=='fixed_epoch_fit'].wall_seconds.sum())
            row['KB_fixed_training_child_seconds']=row['KB_fixed_epoch_seconds']
            row['KB_candidate_predict_seconds']=float(ac[ac.kind=='ensemble_predict'].wall_seconds.sum())
        else:
            row['KB_temporary_full_action_seconds']=None;row['KB_fixed_training_child_seconds']=None;row['KB_candidate_predict_seconds']=None
        row['final_evaluation_context_new_calls']=0 if arm=='T' else 1
        row['final_evaluation_context_shared_source_seconds']=read(OLD/'seeds'/str(seed)/'T/batch5/returned_context/cost.json')['wall_seconds'] if arm=='T' else None
        row['measured_resident_cost_scope']='arm interval plus recorded initial dependencies; cold deployment not measured'
        row['unallocated_shared_initial_recording_seconds']=None if arm in ['E','L','K'] else None
        full.append(row)
    full=pd.DataFrame(full);full.to_csv(OUT/'standalone_full_cost_components.csv',index=False)
    r=pd.read_csv(OUT/'cost_ratio_per_seed.csv');ratio_summary=r.groupby(['arm','comparable_execution_conditions'],dropna=False)[['paired_resident_ratio','uncontrolled_cross_execution_ratio']].median().reset_index();ratio_summary.to_csv(OUT/'cost_ratio_summary.csv',index=False)
    known_kb=full[full.arm=='K'][['seed','KB_temporary_full_action_seconds','KB_fixed_training_child_seconds','KB_candidate_predict_seconds','resident_standalone_seconds']]
    known_kb.to_csv(OUT/'KB_complete_extra_cost_per_seed.csv',index=False)
    scope={'status':'COST_SCOPE_UNRESOLVED','saved_model_actions_and_calls_reconciled':True,'science_matrix_complete':True,
      'old_package_and_failed_run_preserved':True,'original_K_cost_in_research_total_not_new_K_deployment':True,
      'model_GPU_cumulative_seconds':audit['cumulative_GPU_process_seconds'],'model_GPU_cap_seconds':86400,
      'model_GPU_remaining_seconds_not_new_authorization':86400-audit['cumulative_GPU_process_seconds'],
      'full_cold_arm_deployment_seconds':None,'old_full_process_CPU_seconds':None,
      'data_preparation_and_source_copy_CPU_seconds':None,'data_preparation_and_source_copy_wall_seconds':None,
      'old_reporting_failure_CPU_seconds':None,'initial_dependency_recording_overhead_allocation_seconds':None,
      'missing_scope':['arm-isolated cold process deployment','original complete model-process CPU','original action CUDA events','separately timed preparation/copy','unallocated shared-initial recording overhead'],
      'resident_components_are_saved_observations_not_cold_estimates':True,'shared_T_final_context_in_feedback_not_recharged':True,
      'replacement_model_CPU_lifecycle_seconds':life['CPU_user_seconds']+life['CPU_system_seconds'],
      'replacement_supervisor_model_CPU_seconds':stage['CPU_lifecycle_seconds'],'replacement_supervisor_CPU_scope':stage['CPU_scope'],
      'local_array_review':read(OUT/'independent_local_review/independent_review.json'),'no_added_model_calls':True}
    write(OUT/'complete_cost_scope.json',scope)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(30);temp=known_kb.KB_temporary_full_action_seconds.to_numpy();other=known_kb.resident_standalone_seconds.to_numpy()-temp
    ax.bar(x,other,label='Other resident components');ax.bar(x,temp,bottom=other,label='95 full temporary fit actions');ax.set_ylabel('Seconds');ax.set_xlabel('Paired seed order');ax.legend();fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(OUT/('KB_full_state_cost.'+ext),dpi=180)
    plt.close(fig)
    report_rel=read(OUT/'report_artifact.json')['path'];raw=ROOT/'evidence'/TAG/'remote_archive_delivery_20261028'/report_rel;target=ROOT/report_rel
    assert not target.exists(),'preserve existing local report'
    text=raw.read_text(encoding='utf-8')
    # Use the finalized physical-state plot; retain the original remote phase plot in evidence.
    text=text.replace('KB_extra_cost.png','KB_full_state_cost.png')
    text=text.replace('驻留流程包含选样、早停、完整真实重拟合、全部临时更新、池预测、反馈、保存及最终共同评价。','驻留列为已记录臂区间加共享初始依赖的观测费用，覆盖全部模型计算；完整冷进程费用保持未决。主成本表为逐种子中位数，各分量中位数不能直接相加。')
    text=text.replace('独立流程成本各计入一次依赖','独立流程成本各计入一次依赖')
    pairs=pd.read_csv(OUT/'paired_comparisons.csv');ke=pairs[(pairs.candidate=='K')&(pairs.baseline=='E')].iloc[0];kt=pairs[(pairs.candidate=='K')&(pairs.baseline=='T')].iloc[0]
    le=pairs[(pairs.candidate=='L')&(pairs.baseline=='E')].iloc[0];kl=pairs[(pairs.candidate=='K')&(pairs.baseline=='L')].iloc[0]
    text+='\n## 交付独立复核与成本范围\n\n'
    text+='本地独立实现从保存成员数组重建逐步0.10分位数、占位均值和查询轨迹，核对真实标签尺度、轮数来源、训练日程、300条最终标签与八视图holdout，并重做全部配对统计和成本加总；模型加载与调用均为0。复核见[独立结果](../../reports/'+TAG+'/independent_local_review/independent_review.json)。\n\n'
    text+=f"K对E胜/平/负为{int(ke.wins)}/{int(ke.ties)}/{int(ke.losses)}；平均收益{ke.mean_benefit:.6f}，中位数为{ke.median_benefit:.6f}，最大六个正收益种子占全部正收益的{ke.largest6_positive_share_of_positive_sum:.2%}。K对T为{int(kt.wins)}/{int(kt.ties)}/{int(kt.losses)}，平均收益{kt.mean_benefit:.6f}，校正区间整体为负。当前证据支持保留T。\n\n"
    text+=f"L相对E的描述性平均收益{le.mean_benefit:.6f}；K相对L为{kl.mean_benefit:.6f}。两者均不能替代K对T的预定主要比较。\n\n"
    text+='[逐种子完整成本分解](../../reports/'+TAG+'/standalone_full_cost_components.csv)单列95次KB临时更新的完整动作费用、其内部训练阶段以及候选池预测；父级动作与子级训练费用不相加。T末次上下文已在反馈阶段计费，最终共同评价没有新增上下文，依赖费用另列而不重复计费。\n\n'
    text+=md(pd.DataFrame(process)[['execution_phase','full_model_process_wall_seconds','disjoint_primary_action_seconds','unallocated_in_process_overhead_seconds','full_model_process_CPU_seconds']])+'\n\n'
    text+='进程内剩余墙钟包含加载、装配、采集、记录、保存数组审计与关停；加载费用已经包含其中，不另加一次。物理分项见[逐种子账](../../reports/'+TAG+'/physical_cost_per_seed.csv)与[进程闭合](../../reports/'+TAG+'/process_cost_closure.csv)。旧K的被替代费用保留在研究总账；旧报告失败的CPU费用没有独立测量，保持空值。\n\n'
    text+='主成本表中的KB_fixed_epoch_seconds仅为临时训练内部阶段；完整95次临时拟合费用见KB_temporary_full_action_seconds，包括模型构造与状态保存等外层动作。[临时更新成本](../../reports/'+TAG+'/KB_complete_extra_cost_per_seed.csv)保留逐种子对应关系。\n\n'
    text+='冷部署、原批完整CPU、准备/复制的独立计时及共享初始记录开销分配无法从现存计时中完整分离，均保留缺失。驻留已记录费用不冒充冷部署实测；因此科学矩阵完成、保存动作对账通过，但完整成本测量保持COST_SCOPE_UNRESOLVED。[成本范围决定](../../reports/'+TAG+'/complete_cost_scope.json)。\n\n'
    text+='[逐种子成本比及中位数](../../reports/'+TAG+'/cost_ratio_summary.csv)只将原同执行条件的R/E/L对T作为可比较费用比；修订K与旧T的跨执行条件商单列，未用作同条件加速结论。\n\n'
    text+='完整原始修订包位于[evidence](../../evidence/'+TAG+'/remote_archive_delivery_20261028/)，旧批仍保持原路径和FAILED终态。研究累计时间不因本次交付整理重新起算；剩余预算不构成下一轮执行授权。\n'
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text,encoding='utf-8')
    write(OUT/'delivery_review.json',{'status':read(OUT/'stage_decision.json')['status'],'science_matrix_complete':True,'saved_array_and_cost_review':'PASS','complete_cost_measurement':False,'report_path':str(target.relative_to(ROOT)),'raw_remote_report_preserved':str(raw.relative_to(ROOT)),'additional_model_calls':0,'stopped_after_authorized_delivery':True,'time_unix':time.time()})
    print(json.dumps({'report':str(target),'status':read(OUT/'stage_decision.json')['status'],'cumulative_GPU_seconds':scope['model_GPU_cumulative_seconds']}))
if __name__=='__main__':main()
