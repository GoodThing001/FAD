"""A cold deployment endpoint; the request contains no query labels."""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
from .formal_fixed import ROOT,OUT,CFG,write
from scripts.reproduction.rna_feature_adaptation_round16_20261027.deployment_features import extract


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
    request=json.loads(Path(a.request).read_text());assert not {'truth','labels','gbsa','dock'}&set(request)
    dest=Path(a.destination);dest.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    plan=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'))
    x=extract(request['sequences'],request['columns'],request.get('structure_folder'));feature_seconds=time.perf_counter()-started
    sys.path.insert(0,str(ROOT/plan['source_path']/'src'))
    import torch
    from tabicl import TabICLRegressor
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(28*2**30/torch.cuda.get_device_properties(0).total_memory)
    t=time.perf_counter();est=TabICLRegressor.load(request['state_path']);torch.cuda.synchronize();restore=time.perf_counter()-t
    from scripts.reproduction.tabicl_round10_20261025.model import Recorder
    rec=Recorder(est);t=time.perf_counter();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
    with torch.inference_mode():prediction,parts=rec.predict(x,capture=True)
    end.record();torch.cuda.synchronize();rec.close()
    np.savez_compressed(dest/'prediction.npz',prediction=prediction,raw_views=parts['raw'],canonical_index=request['canonical_indices'])
    write(dest/'components.json',{'status':'COMPLETE_COLD_ENDPOINT','feature_assembly_seconds':feature_seconds,
          'state_restore_seconds':restore,'resident_prediction_seconds':time.perf_counter()-t,'CUDA_ms':start.elapsed_time(end),
          'endpoint_component_wall_seconds':time.perf_counter()-started,'predict_calls':1,'logical_views':8,'new_contexts':0,'query_labels_accepted':False})


if __name__=='__main__':main()
