"""Summarize saved component measurements without loading fitted models."""
from pathlib import Path
import csv,json,time
ROOT=Path(__file__).resolve().parents[1]
NAME='ernie_round13_B_recovery1_20261026'
REPORT=ROOT/'reports'/NAME
RUNS=ROOT/'evidence'/NAME/'runs'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    rows=[];encoder_states={'PT':0,'RND':0}
    def add(component,unit,measure,seconds=None,cpu=None,cuda=None,rss=None,gpu=None):
        rows.append(dict(component=component,unit=unit,measure=measure,wall_seconds=seconds,cpu_seconds=cpu,cuda_ms=cuda,host_peak_rss_gib=rss,gpu_peak_allocated_gib=gpu))
    inherited=read(REPORT/'continuation_acceptance.json')['inherited_ledger']
    add('inherited_failed_encoder_process','original_batch','cumulative_includes_completed_PT_and_failed_RND_setup',inherited['encoder_wall_seconds'])
    for p in sorted((REPORT/'process_costs').glob('*.json')):
        d=read(p);add('runner_process',p.stem,'complete_process_wall',d['wall_seconds'])
    for p in sorted((REPORT/'stages').glob('*.json')):
        d=read(p);add('entrypoint',p.stem,'entrypoint_wall_CPU_RSS',d['wall_seconds'],d.get('cpu_seconds'),rss=d.get('peak_rss_gib'))
    for p in RUNS.glob('*/checkpoints/runtime.json'):
        d=read(p);q=d['measured'];add('TabICL_runtime',p.parent.parent.name,'runtime_initialization',q['wall_seconds'],q.get('cpu_seconds'),q.get('cuda_ms'))
        add('TabICL_runtime',p.parent.parent.name,'cold_module_and_runtime',d['cold_runtime_initialization_seconds'])
    for p in (RUNS/(NAME+'_trees')/'checkpoints/cells').glob('*.json'):
        d=read(p);unit=f"{d['phase']}_{d['seed']}_{d['recipe_id']}"
        if d['recipe_id']=='B_FUSION':add('rank_fusion',unit,'rank_assembly',d['rank_seconds'])
        else:
            add('fixed_tree_reference',unit,'preprocessing',d['preprocessing_seconds'])
            add('fixed_tree_reference',unit,'fit',d['fit_seconds'],d['fit_cpu_seconds'])
            add('fixed_tree_reference',unit,'prediction',d['prediction_seconds'])
    for path in RUNS.glob('*/checkpoints/*_costs.json'):
        d=read(path)
        if 'per_input' not in d:continue
        encoder_states[path.stem.split('_')[0]]+=1
        unit=path.parent.parent.name+'/'+path.stem
        add('encoder',unit,'physical_state_wall',d.get('physical_state_seconds'),rss=d.get('host_rss_gib'),gpu=d.get('cuda_allocated_gib'))
        for key in ['load_or_initialization','device_setup']:
            q=d.get(key,{})
            add('encoder',unit,key,q.get('wall_seconds'),q.get('cpu_seconds'),q.get('cuda_ms'))
        inputs=d['per_input']
        add('encoder',unit,'sequence_loop_wall',d.get('loop_wall_seconds'),sum(x['cpu_seconds'] for x in inputs),sum(x['cuda_ms'] for x in inputs))
        add('encoder',unit,'forward_wall_sum',sum(x['forward_wall_seconds'] for x in inputs))
        add('encoder',unit,'input_assembly_and_readout_combined',sum(x['wall_seconds']-x['forward_wall_seconds'] for x in inputs))
    for p in RUNS.glob('*/checkpoints/*_resource.json'):
        d=read(p);unit=p.parent.parent.name+'/'+p.stem
        for key in ['fit','prediction']:
            q=d[key];add('TabICL',unit,key,q['wall_seconds'],q.get('cpu_seconds'),q.get('cuda_ms'),d.get('host_rss_gib'),d.get('cuda_allocated_gib'))
        if d.get('model_save_seconds') is not None:add('TabICL',unit,'official_fitted_model_save',d['model_save_seconds'])
    for p in RUNS.glob('*/checkpoints/deployment.json'):
        d=read(p);unit=p.parent.parent.name
        add('TabICL_deployment',unit,'query_feature_assembly',d['feature_seconds'])
        for key in ['state_restore','prediction']:
            q=d[key];add('TabICL_deployment',unit,key,q['wall_seconds'],q.get('cpu_seconds'),q.get('cuda_ms'),d.get('host_rss_gib'),d.get('cuda_allocated_gib'))
    with (REPORT/'component_costs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    ledger=read(REPORT/'call_ledger.json');accepted=read(REPORT/'independent_audit.json')
    assert accepted['status']=='PASS' and accepted['prediction_cells']==480
    assert encoder_states=={'PT':8,'RND':8}
    summary={'status':'SAVED_COMPONENT_COSTS_SUMMARIZED','rows':len(rows),'source':'existing JSON/CSV measurements only; no weights or fitted models loaded','missing_measurements':'empty fields; never zero imputed','components_overlap':'physical process, entrypoint and subcomponent rows are nested; do not sum all rows','inherited_failed_setup_retained':True,'PT_load_records_including_one_inherited':encoder_states['PT'],'RND_initialization_records':encoder_states['RND'],'failed_RND_setup_before_initialization':1,'cumulative_encoder_wall_seconds':ledger['encoder_wall_seconds'],'cumulative_B_model_wall_seconds':ledger['model_wall_seconds'],'written_unix':time.time()}
    (REPORT/'component_costs_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary))
if __name__=='__main__':main()
