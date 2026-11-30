"""Bounded native synthetic feasibility driver through the experiment runner."""
import argparse, importlib.metadata, json, os, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.tabicl_finetune_round15_feasibility_recovery2_20261026.common import (
    OUT, TAG, CFG, plan, read, write, prepare, check_seed_contract)
from scripts.reproduction.tabicl_finetune_round15_feasibility_recovery2_20261026.process_accounting import NVML,execute


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);args=parser.parse_args()
    p=plan();assert time.time()<p['task_deadline_unix'];assert not (OUT/'call_ledger.json').exists()
    inherited=read(CFG/'inherited_call_ledger.json');inherited['status']='RUNNING_SYNTHETIC_ONLY';write(OUT/'call_ledger.json',inherited)
    try:
        prepare();check_seed_contract();(OUT/'logs').mkdir();nvml=NVML()
        from scripts.reproduction.tabicl_finetune_round15_feasibility_recovery2_20261026.worker import setup
        # This admission imports the exact interface without constructing or loading a model.
        sys.path.insert(0,str(ROOT/p['source_path']/'src'))
        from tabicl import FinetunedTabICLRegressor,TabICLRegressor
        from tabicl.__about__ import __version__
        from tabicl._finetune.data import count_chunks
        import inspect
        assert __version__=='2.2.0' and count_chunks(1442,10000)==1
        signature=inspect.signature(FinetunedTabICLRegressor)
        assert all(k in signature.parameters for k in p['native_kwargs'])
        assert (ROOT/p['weight_path']).is_file()
        lock=read(ROOT/'configs/experiments/tabicl_round10_20261025/environment_lock.json')
        packages={k:importlib.metadata.version(k) for k in lock['packages']}
        assert packages==lock['packages'],'frozen_base_dependency_drift'
        extras={k:importlib.metadata.version(k) for k in ['transformers','wandb','safetensors','accelerate']}
        write(OUT/'environment.json',{'python':sys.version,'executable':sys.executable,'base_packages':packages,
            'extra_packages':extras,'source_path':p['source_path'],'source_commit':p['source_commit'],
            'source_version':__version__,'environment_kind':'dedicated venv with read-only inherited frozen site-packages',
            'base_environment_modified':False,'new_weights_downloaded':False,
            'static_inventory':'2*(1+3) validations,2 F contexts,4 D contexts,8 external predicts,80 views',
            'official_forward_loss_and_selection_modified':False})
        write(OUT/'static_admission.json',{'status':'PASS_STATIC_CALL_INVENTORY','model_calls':0,'chunks_per_epoch':1,
            'inner_F_rows':1442,'inner_V_rows':161,'meta_context_rows':1154,'meta_query_rows':288,
            'internal_validation_FP32_explicit':True,'external_inference_FP32_explicit':True})
        def action(name,mode,**values):
            d=read(OUT/'call_ledger.json');remaining=min(p['task_deadline_unix']-time.time(),1800-d['GPU_stage_wall_seconds'])
            if remaining<=0:raise TimeoutError('cumulative_time_limit')
            command=[sys.executable,'-m','scripts.reproduction.'+TAG+'.worker','--mode',mode]
            for key,value in values.items():command+=['--'+key,str(value)]
            write(OUT/'active_action.json',{'name':name,'mode':mode,'started_unix':time.time(),**values})
            print('START',name,flush=True)
            result=execute(command,OUT/'logs'/(name+'.log'),ROOT,remaining,True,nvml)
            write(OUT/'resources'/(name+'.json'),result)
            d=read(OUT/'call_ledger.json');d['GPU_stage_wall_seconds']+=result['wall_seconds'];d['actions'].append(name)
            write(OUT/'call_ledger.json',d)
            if result['returncode'] or result['failure']:raise RuntimeError('failed_'+name+': '+str(result['failure']))
            assert result['GPU_memory_samples']>0,'missing_process_memory'
            print('COMPLETE',name,result['wall_seconds'],flush=True)
        assert p['remaining_native_finetune_attempts']==1
        action('recovery2_native_fit1','finetune',rep=1)
        for arm in ['fit1','T','zero']:action('D_context_'+arm,'context',arm=arm)
        for arm in ['fit1']:
            for query in ['original401','single','changed401']:action('predict_'+arm+'_'+query,'predict',arm=arm,query=query)
        for arm in ['T','zero']:action('predict_'+arm+'_original401','predict',arm=arm,query='original401')
        from scripts.reproduction.tabicl_finetune_round15_feasibility_recovery2_20261026.audit_partial import audit
        audit()
        d=read(OUT/'call_ledger.json')
        assert d['attempts']['native_finetunes']==2 and d['completed']['native_finetunes']==1
        assert all(d['attempts'][k]<=p['caps'][k] for k in p['caps'])
        d['status']='INCOMPLETE_INDEPENDENT_REPEAT_BUDGET_EXHAUSTED';write(OUT/'call_ledger.json',d)
        write(OUT/'INCOMPLETE.json',{'status':d['status'],'completed_unix':time.time(),
            'recovery_elapsed_seconds':time.time()-p['task_start_unix'],'cumulative_execution_seconds':p['prior_execution_seconds']+time.time()-p['task_start_unix'],'real_data_training_started':False,'ledger':d})
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text('status,independent_repeat_complete\nINCOMPLETE_INDEPENDENT_REPEAT_BUDGET_EXHAUSTED,0\n',encoding='utf-8')
        return 4
    except BaseException as exc:
        d=read(OUT/'call_ledger.json');d['status']='STOPPED_NO_RETRY';write(OUT/'call_ledger.json',d)
        write(OUT/'FAILED.json',{'status':'STOPPED_NO_RETRY','reason':repr(exc),'traceback':traceback.format_exc(),
            'time_unix':time.time(),'recovery_elapsed_seconds':time.time()-p['task_start_unix'],'cumulative_execution_seconds':p['prior_execution_seconds']+time.time()-p['task_start_unix'],'ledger':d})
        raise


if __name__=='__main__':sys.exit(main())
