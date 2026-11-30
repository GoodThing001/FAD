"""Canonical full input measurement charged to remaining technical D budget."""
import argparse,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual2.common import OUT,TAG,read,write,plan
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual2.process_accounting import NVML,execute


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    ledger=read(OUT/'call_ledger.json');limits=plan();started=time.time()
    assert ledger['attempts']['native_finetunes']==0 and ledger['attempts']['D_contexts']==0
    write(OUT/'canonical_width_scope.json',{'status':'FIXED_INPUT_CANONICALIZATION_ONLY','prior_ledger':ledger,
          'additional_D_contexts_max':1,'additional_external_predicts_max':1,'additional_views_max':8,
          'technical_caps_changed':False,'original_deadline_unix':limits['task_deadline_unix'],
          'changed_columns':'20 exact adjacent left/right stacking aliases; no physical/scientific feature removed',
          'uses_remaining_reserved_complete_D_context_and_external_prediction_allowance':True})
    name='width_canonical_ALL';command=[sys.executable,'-m','scripts.reproduction.'+TAG+'.worker','--mode','width','--width','canonical_ALL']
    write(OUT/'active_action.json',{'name':name,'started_unix':started})
    result=execute(command,OUT/'logs'/(name+'.log'),ROOT,min(limits['task_deadline_unix']-time.time(),limits['GPU_stage_wall_seconds']-ledger['GPU_stage_wall_seconds']),True,NVML())
    write(OUT/'resources'/(name+'.json'),result)
    ledger=read(OUT/'call_ledger.json');ledger['GPU_stage_wall_seconds']+=result['wall_seconds'];ledger['actions'].append(name)
    ledger['status']='NOT_COMPLETE_RESOURCE_FEASIBILITY' if result['failure'] or result['returncode'] else 'CANONICAL_WIDTH_COMPLETE'
    write(OUT/'call_ledger.json',ledger)
    write(OUT/'canonical_width_decision.json',{'status':ledger['status'],'resource_result':result,'real_gbsa_scores':0,'native_finetunes':0,'ledger':ledger})
    if result['failure'] or result['returncode']:return 4
    Path(a.output).write_text('status\nCANONICAL_WIDTH_COMPLETE\n',encoding='utf-8')
    return 0


if __name__=='__main__':sys.exit(main())
