"""User-authorized 28GiB verification, inheriting all prior technical accounting."""
import argparse,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.common import OUT,plan,read,write
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.process_accounting import NVML,execute
PACKAGE='rna_feature_adaptation_round16_20261027_dual2'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    limits=plan();nvml=NVML();start=time.time()
    def action(name,mode,**kwargs):
        ledger=read(OUT/'call_ledger.json')
        command=[sys.executable,'-m','scripts.reproduction.'+PACKAGE+'.worker','--mode',mode]
        for k,v in kwargs.items():command+=['--'+k,str(v)]
        write(OUT/'active_action.json',{'name':name,'started_unix':time.time(),'resource_revision':2,**kwargs})
        print('START',name,flush=True)
        result=execute(command,OUT/'logs'/(name+'.log'),ROOT,min(limits['task_deadline_unix']-time.time(),limits['GPU_stage_wall_seconds']-ledger['GPU_stage_wall_seconds']),True,nvml)
        write(OUT/'resources'/(name+'.json'),result)
        ledger=read(OUT/'call_ledger.json');ledger['GPU_stage_wall_seconds']+=result['wall_seconds'];ledger['actions'].append(name);write(OUT/'call_ledger.json',ledger)
        if result['failure'] or result['returncode']:raise RuntimeError(name+': '+str(result['failure']))
        print('COMPLETE',name,result['wall_seconds'],flush=True)
    try:
        action('width_P_chunk','width',width='P_chunk')
        action('width_canonical_ALL_chunk','width',width='canonical_ALL_chunk')
        for rep in [1,2]:action('native_fit'+str(rep),'finetune',rep=rep)
        for arm in ['fit1','fit2','T','zero']:action('D_context_'+arm,'context',arm=arm)
        for arm in ['fit1','fit2']:
            for query in ['original401','single','changed401']:action('predict_'+arm+'_'+query,'predict',arm=arm,query=query)
        for arm in ['T','zero']:action('predict_'+arm,'predict',arm=arm,query='original401')
        from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.audit import audit
        audit()
        action('native_max_AF_fit3','finetune',rep=3)
        write(OUT/'technical_dual2_decision.json',{'status':'PASS_TECHNICAL_RESOURCE_REVISION2','science_scores':0,'ledger':read(OUT/'call_ledger.json')})
        Path(a.output).write_text('status\nPASS_TECHNICAL_RESOURCE_REVISION2\n',encoding='utf-8')
        return 0
    except BaseException as exc:
        write(OUT/'technical_dual2_failure.json',{'reason':repr(exc),'traceback':traceback.format_exc(),'ledger':read(OUT/'call_ledger.json'),'elapsed_seconds':time.time()-start,'automatic_retry':False})
        raise


if __name__=='__main__':sys.exit(main())
