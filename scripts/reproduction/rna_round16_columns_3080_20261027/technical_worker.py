"""One predeclared context and query on synthetic labels, without GBSA scoring."""
import argparse,json,os,time,traceback
import numpy as np
from .common import ROOT,OUT,write,Runtime


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);a=parser.parse_args()
    folder=OUT/'technical';case=a.case;ledger={'model_loads_attempted':0,'model_loads_completed':0,'contexts_attempted':0,'contexts_completed':0,'predicts_attempted':0,'predicts_completed':0,'views_charged':0,'views_completed':0}
    def charge(key,value):
        ledger[key]+=value;write(folder/(case+'_ledger.json'),ledger)
        assert ledger['contexts_attempted']<=1 and ledger['predicts_attempted']<=1 and ledger['views_charged']<=8
    try:
        start=time.time();charge('model_loads_attempted',1);runtime=Runtime(4. if case.startswith('parallel') else 8.);charge('model_loads_completed',1)
        z=np.load(ROOT/'reports/rna_feature_adaptation_round16_20261027/features_canonical.npz')
        x=z['P'] if case.endswith('P') else np.column_stack([z['P'],z['extra'][:,[0]]])
        y=np.random.default_rng(202610271602).standard_normal(2004)
        write(folder/(case+'_ready.json'),{'pid':os.getpid(),'ready_unix':time.time(),'load_seconds':runtime.load_seconds})
        if case.startswith('parallel'):
            while not (folder/'parallel_go.json').exists():
                assert time.time()-start<300,'parallel_barrier_timeout';time.sleep(.1)
        pred,raw,cost=runtime.run(x,y,np.arange(1603),np.arange(1603,2004),3607579034,charge)
        np.savez_compressed(folder/(case+'.npz'),prediction=pred,raw_views=raw)
        import importlib.metadata as metadata
        write(folder/(case+'_result.json'),{'status':'COMPLETE_SYNTHETIC_LABEL_CHECK','cost':cost,'process_wall_seconds':time.time()-start,
          'model_load_seconds':runtime.load_seconds,'model_loads':1,'real_gbsa_read':False,
          'environment':{name:metadata.version(name) for name in ['torch','numpy','scipy','pandas','scikit-learn','einops','psutil']},
          'CUDA_runtime':runtime.torch.version.cuda,'GPU':runtime.torch.cuda.get_device_name(0)})
    except BaseException as exc:
        write(folder/(case+'_FAILED.json'),{'error':repr(exc),'traceback':traceback.format_exc(),'ledger':ledger});raise


if __name__=='__main__':main()
