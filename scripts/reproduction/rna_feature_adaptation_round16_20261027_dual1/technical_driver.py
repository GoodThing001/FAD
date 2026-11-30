"""Serial resource measurements and native synthetic verification, before scores."""
import argparse,json,sys,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual1.common import OUT,CFG,TAG,plan,read,write,prepare,check_seed_contract
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual1.process_accounting import NVML,execute


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    assert not (OUT/'call_ledger.json').exists()
    limits=plan();limits.update(task_start_unix=time.time(),task_deadline_unix=time.time()+7200)
    write(CFG/'limits_active.json',limits)
    ledger={'status':'RUNNING_BOUNDED_TECHNICAL','attempts':{k:0 for k in limits['caps']},'completed':{k:0 for k in limits['caps']},'GPU_stage_wall_seconds':0.,'actions':[]}
    write(OUT/'call_ledger.json',ledger)
    try:
        prepare();check_seed_contract();(OUT/'logs').mkdir(exist_ok=True);nvml=NVML()
        from sklearn.preprocessing import StandardScaler
        z=np.load(OUT/'inputs/synthetic.npz')
        expected=StandardScaler().fit(z['y'][z['F']].astype(np.float32).reshape(-1,1))
        assert np.array_equal(expected.mean_,[z['y'][z['F']].astype(np.float32).mean(dtype=np.float64)])
        write(OUT/'recording_contract_checks.json',{'status':'PASS_CPU_STATISTICS_REFERENCE_NO_MODEL','source_precision':'ordinary estimator float32 then StandardScaler; meta-batch independent native float64 path','mean':expected.mean_.tolist(),'scale':expected.scale_.tolist(),'model_calls':0})
        def action(name,mode,**values):
            state=read(OUT/'call_ledger.json');remaining=min(limits['task_deadline_unix']-time.time(),3600-state['GPU_stage_wall_seconds'])
            if remaining<=0:raise TimeoutError('bounded_technical_time')
            command=[sys.executable,'-m','scripts.reproduction.'+TAG+'.worker','--mode',mode]
            for k,v in values.items():command+=['--'+k,str(v)]
            write(OUT/'active_action.json',{'name':name,'started_unix':time.time(),**values})
            print('START',name,flush=True)
            result=execute(command,OUT/'logs'/(name+'.log'),ROOT,remaining,True,nvml)
            write(OUT/'resources'/(name+'.json'),result)
            state=read(OUT/'call_ledger.json');state['GPU_stage_wall_seconds']+=result['wall_seconds'];state['actions'].append(name);write(OUT/'call_ledger.json',state)
            if result['returncode'] or result['failure']:raise RuntimeError('action_failed_'+name+': '+str(result['failure']))
            print('COMPLETE',name,result['wall_seconds'],flush=True)
        # Every size uses actual label-free feature values and synthetic labels.
        for width in ['P','single','max_AF','ALL']:action('width_'+width,'width',width=width)
        for rep in [1,2]:action('native_fit'+str(rep),'finetune',rep=rep)
        for arm in ['fit1','fit2','T','zero']:action('D_context_'+arm,'context',arm=arm)
        for arm in ['fit1','fit2']:
            for query in ['original401','single','changed401']:action('predict_'+arm+'_'+query,'predict',arm=arm,query=query)
        for arm in ['T','zero']:action('predict_'+arm,'predict',arm=arm,query='original401')
        from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual1.audit import audit
        audit()
        write(OUT/'technical_decision.json',{'status':'PASS_BOUNDED_TECHNICAL','formal_scores_started':False})
        Path(a.output).write_text('status\nPASS_BOUNDED_TECHNICAL\n',encoding='utf-8')
        return 0
    except BaseException as exc:
        state=read(OUT/'call_ledger.json');state['status']='STOPPED_TECHNICAL_FAILURE';write(OUT/'call_ledger.json',state)
        write(OUT/'technical_failure.json',{'status':'NOT_COMPLETE','reason':repr(exc),'traceback':traceback.format_exc(),'active_action':read(OUT/'active_action.json') if (OUT/'active_action.json').exists() else None,'ledger':state,'failed_unix':time.time(),'formal_scores_started':False})
        raise


if __name__=='__main__':sys.exit(main())
