"""Supplement complete saved-record delivery with actual row counts and phase costs."""
from pathlib import Path
import json,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/tabpfn35_native_recovery2_20261028'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    dest=OUT/'delivery_review';dest.mkdir(exist_ok=True);schedule=read(OUT/'action_schedule.json');rows=[];components=[]
    sources=[(spec['id'],OUT/'actions'/spec['id'],spec['stage']) for spec in schedule.values()]
    sources += [('historical_failed_'+key,OUT/'historical_failed_actions'/key,'failed_inherited') for key in ['original_P','recovery1_P']]
    for key,folder,stage in sources:
        physical=read(folder/'physical_process_cost.json');inputfile=folder/'input_indices_and_truth.npz'
        if inputfile.exists():
            z=np.load(inputfile);ntrain=len(z['train']);nquery=len(z['test'])
        else:ntrain=nquery=None
        point=folder/'original/prediction.npz';n_saved=len(np.load(point)['prediction']) if point.exists() else None
        row={k:v for k,v in physical.items() if k not in ['resource_samples','argv']};row.update(action=key,stage=stage,scheduled_query_rows_hint=row.pop('query_rows',None),actual_training_rows=ntrain,requested_query_rows=nquery,saved_original_prediction_rows=n_saved,accepted_action=(folder/'COMPLETE.json').exists());rows.append(row)
        component=read(folder/'component_costs.json') if (folder/'component_costs.json').exists() else None
        worker=read(folder/'process_resources.json') if (folder/'process_resources.json').exists() else None
        failed=read(folder/'FAILED.json') if (folder/'FAILED.json').exists() else None
        nested=(component or failed or {}).get('components',{});native=nested.get('native_nested_components',{});speed=read(folder/'native_speed_metrics.json') if (folder/'native_speed_metrics.json').exists() else {};times=(component or {}).get('predictions',[])
        components.append({'action':key,'stage':stage,'flow':physical['flow'],'seed':physical['seed'],'full_process_wall_seconds':physical['full_cold_process_seconds'],'full_process_CPU_seconds':physical['full_child_CPU_seconds'],'worker_body_wall_seconds':(worker or {}).get('worker_body_wall_seconds'),'worker_body_CPU_seconds':(component or {}).get('CPU_component_seconds'),'outside_worker_body_CPU_seconds':physical['full_child_CPU_seconds']-component['CPU_component_seconds'] if component else None,'outside_worker_body_CPU_scope':'startup/imports and exit/receipt; derived difference, not a pure import timer','input_encoding_seconds':nested.get('data_read_and_encoding_seconds'),'constructor_seconds':nested.get('adapter_constructor_seconds'),'fit_seconds':nested.get('fit_seconds'),'weight_load_or_initialize_seconds':native.get('weight_initialize_seconds',native.get('weight_load_seconds')),'native_dataset_preprocessing_seconds':native.get('input_and_dataset_preprocessing_seconds'),'native_fit_preprocessing_seconds':speed.get('fit_preprocessing_seconds'),'native_predict_forward_seconds_last_query':speed.get('predict_model_forward_seconds'),'separate_output_save_seconds':None,'separate_state_snapshot_seconds':None,'predict_component_seconds':sum(t['wall_seconds'] for t in times) if times else None,'predict_CUDA_event_ms':sum(t['CUDA_event_ms'] for t in times) if times else None,'peak_child_RSS_GiB':physical['peak_child_RSS_GiB'],'peak_tree_RSS_sampled_GiB':physical['peak_tree_RSS_GiB_sampled'],'peak_GPU_process_sampled_GiB':physical['peak_GPU_process_GiB_sampled'],'Torch_peak_allocated_GiB':(worker or {}).get('Torch_peak_allocated_GiB'),'Torch_peak_reserved_GiB':(worker or {}).get('Torch_peak_reserved_GiB'),'cost_components_nested_not_additive':True})
    frame=pd.DataFrame(rows);assert len(frame)==221;frame.to_csv(dest/'physical_costs_with_actual_rows.csv',index=False);pd.DataFrame(components).to_csv(dest/'component_costs.csv',index=False)
    frame.groupby(['stage','flow'],dropna=False).agg(physical_actions=('action','count'),summed_serial_process_wall_seconds=('full_cold_process_seconds','sum'),summed_child_CPU_seconds=('full_child_CPU_seconds','sum'),maximum_GPU_process_GiB=('peak_GPU_process_GiB_sampled','max'),maximum_RSS_GiB=('peak_child_RSS_GiB','max')).reset_index().to_csv(dest/'costs_by_stage_and_flow.csv',index=False)
    decision=read(OUT/'stage_decision.json');science=pd.read_csv(OUT/'per_seed_metrics.csv')
    assert len(science)==180 and science.groupby(['phase','flow']).size().eq(30).all()
    train=frame[frame.stage=='main'];assert all(train[train.phase=='random'].actual_training_rows==1603) and all(train[train.phase=='random'].requested_query_rows==401)
    assert (train.actual_training_rows+train.requested_query_rows).eq(2004).all()
    summary=[]
    for flow in ['T','P','C']:
        f=OUT/'actions'/('synthetic_'+flow)
        for variant in ['original','single','changed']:
            precision=read(f/variant/'forward_precision_actual.json');record={'flow':flow,'query':variant,'views':precision['views'],'training_isolated':precision.get('training_state_isolated',precision['training_snapshot_unchanged']),'field_differences':precision.get('all_state_difference_count',0),'explained_execution_differences':precision.get('explained_execution_metadata_count',0),'GPU_statistics_and_prefix':precision.get('GPU_training_prefix_and_statistics_valid')}
            summary.append(record)
    pd.DataFrame(summary).to_csv(dest/'synthetic_isolation_summary.csv',index=False)
    assert frame[frame.stage=='main'].hardware_UUID.notna().all() and frame[frame.stage=='main'].hardware_UUID.nunique()==1
    totals={'status':'PASS_ACTUAL_ROWS_AND_FULL_COST_SCOPE','physical_rows':221,'valid_actions':219,'historical_failures':2,'main_outputs':180,'repeat_outputs':18,'cold_actions':18,'group_training_rows_range':[int(train[train.phase=='group'].actual_training_rows.min()),int(train[train.phase=='group'].actual_training_rows.max())],'group_query_rows_range':[int(train[train.phase=='group'].requested_query_rows.min()),int(train[train.phase=='group'].requested_query_rows.max())],'cumulative_model_process_seconds':float(frame.full_cold_process_seconds.sum()),'contexts_predicts_ledger':read(OUT/'call_ledger.json'),'new_model_calls_for_delivery':0,'actual_hardware_from_main_actions':train[['hardware','hardware_UUID','physical_GPU_index']].drop_duplicates().to_dict('records'),'missing_historical_UUID_not_backfilled':True,'cold_deployment_wall_qualification_evaluable':True,'separate_component_timing_complete':False,'whole_research_CPU_seconds':None,'missing_separate_cost_components':['remote driver final array audit, distance summary and plotting CPU/wall','per-action state snapshot CPU/wall','per-action output saving CPU/wall','historical human waiting duration'],'qualification_unchanged_by_row_count_annotation':True};(dest/'cost_scope_review.json').write_text(json.dumps(totals,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(totals,ensure_ascii=False))
if __name__=='__main__':main()
