"""Execute the provided native CPU verifier and a model-free batch fixture."""
import sys,time,platform,importlib.metadata as md
import numpy as np
from .common import ROOT,OUT,CFG,read,write
def main():
    started=time.time();cpu=time.process_time();dest=OUT/'execution_preparation/cpu_environment_verification';assert not dest.exists()
    from . import verify_command_contract as prepared
    from .adapters import PFN
    prepared.OUT=dest;prepared.native_check.adapters.PFN.install_state_tracing=PFN.install_state_tracing;prepared.main()
    from .protocol import Oracle,select_batch
    truth=np.random.default_rng(202610291904).normal(size=2004);initial=np.arange(200);pool=np.arange(200,1603);holdout=np.arange(1603,2004);ids=np.array([f'fixture_{i:05}' for i in range(2004)]);oracle=Oracle(truth,initial,pool,holdout,ids);rejections=[]
    def reject(name,call):
        try:call()
        except AssertionError:rejections.append(name)
        else:raise AssertionError(name+' was not rejected')
    reject('unsubmitted_reveal',lambda:oracle.reveal(pool[:20]));reject('holdout_submission',lambda:oracle.submit(holdout[:20],dest/'fixture/invalid_holdout'));reject('duplicate_submission',lambda:oracle.submit(np.repeat(pool[0],20),dest/'fixture/invalid_duplicates'))
    for batch in range(5):
        remaining=pool[~np.isin(pool,oracle.queried)];chosen=remaining[select_batch(np.arange(len(remaining),dtype=float),ids[remaining])];oracle.submit(chosen,dest/'fixture'/str(batch+1));reject('mismatched_committed_return'+str(batch),lambda:oracle.reveal(chosen[::-1]));returned=oracle.reveal(chosen);assert np.array_equal(returned,truth[chosen])
    assert len(oracle.queried)==len(set(oracle.queried))==100 and not set(oracle.queried)&set(holdout)
    reject('already_queried_submission',lambda:oracle.submit(pool[:20],dest/'fixture/already_queried'))
    schedule=read(CFG/'schedule.json');from .budget_contract import derive
    expected=derive(schedule,read(OUT/'command_validation/budget_contract.json'));assert expected==read(CFG/'expected_completion.json')
    assert len([s for s in schedule if s['stage']=='main' and s['selected_by']!=s['arm']])==60
    assert all(s['selected_by']!=s['arm'] for s in schedule if '_on_' in s['id'])
    write(dest/'controller_fixture.json',{'status':'PASS_5_COMPLETE_BATCHES_AND_DIAGONAL_REUSE','queries':100,'expected_rejections':rejections,'holdout_isolated':True,'diagonal_predictions_reused_without_new_context':True,'new_model_calls':0})
    import torch
    assert not torch.cuda.is_initialized() and not prepared.native_check.FORBIDDEN
    write(dest/'execution_receipt.json',{'status':'PASS_ORIGINAL_LINUX_ENVIRONMENT_AND_CONTROLLER','started_unix':started,'finished_unix':time.time(),'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu,'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':{k:md.version(k) for k in ['tabpfn','torch','numpy','pandas','scipy','scikit-learn','skrub']},'model_contexts':0,'model_predicts':0,'CUDA_initialized':False,'source':'prepared verify_command_contract.main with independent output; actual execution adapter tracing method'})
    print('PASS_ORIGINAL_LINUX_ENVIRONMENT_AND_CONTROLLER')
if __name__=='__main__':main()
