"""Saved-array audit followed by the remaining predeclared wide native fit."""
import argparse,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.common import OUT,plan,read,write
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.process_accounting import NVML,execute


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    try:
        from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.audit import audit
        audit()
        limits=plan();ledger=read(OUT/'call_ledger.json')
        assert ledger['completed']['native_finetunes']==2
        name='native_max_AF_fit3';write(OUT/'active_action.json',{'name':name,'started_unix':time.time()})
        command=[sys.executable,'-m','scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.worker','--mode','finetune','--rep','3']
        result=execute(command,OUT/'logs'/(name+'.log'),ROOT,min(limits['task_deadline_unix']-time.time(),limits['GPU_stage_wall_seconds']-ledger['GPU_stage_wall_seconds']),True,NVML())
        write(OUT/'resources'/(name+'.json'),result)
        ledger=read(OUT/'call_ledger.json');ledger['GPU_stage_wall_seconds']+=result['wall_seconds'];ledger['actions'].append(name);write(OUT/'call_ledger.json',ledger)
        if result['returncode'] or result['failure']:raise RuntimeError(name+': '+str(result['failure']))
        write(OUT/'technical_final_decision.json',{'status':'PASS_TECHNICAL','actual_scientific_scores':0,'ledger':ledger,'fixed_width_and_P12_native_and_max_AF_native':'PASS'})
        Path(a.output).write_text('status\nPASS_TECHNICAL\n',encoding='utf-8');return 0
    except BaseException as exc:
        write(OUT/'technical_dual3_failure.json',{'reason':repr(exc),'traceback':traceback.format_exc(),'ledger':read(OUT/'call_ledger.json'),'native_P12_audit':read(OUT/'independent_audit.json') if (OUT/'independent_audit.json').exists() else None})
        raise


if __name__=='__main__':sys.exit(main())
