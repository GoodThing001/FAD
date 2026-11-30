"""Independent review of the four completed calls, without model imports."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_round16_columns_3080_20261027.common import OUT,CFG,write


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);a=parser.parse_args()
    folder=OUT/'technical';destination=OUT/'recording1';destination.mkdir(exist_ok=False)
    failure=json.loads((folder/'FAILED.json').read_text(encoding='utf-8'))
    assert 'NameError' in failure['error'] and 'Path' in failure['error'] and 'Path(a.output)' in failure['traceback']
    assert not list(folder.glob('*_FAILED.json'))
    cases=['serial_P','serial_single','parallel_P','parallel_single'];results={};ledger={}
    for case in cases:
        results[case]=json.loads((folder/(case+'_result.json')).read_text(encoding='utf-8'))
        assert results[case]['status']=='COMPLETE_SYNTHETIC_LABEL_CHECK' and not results[case]['real_gbsa_read']
        for key,value in json.loads((folder/(case+'_ledger.json')).read_text(encoding='utf-8')).items():ledger[key]=ledger.get(key,0)+value
        z=np.load(folder/(case+'.npz'));assert z['raw_views'].shape==(8,401) and z['prediction'].shape==(401,)
        assert np.isfinite(z['raw_views']).all() and np.allclose(z['raw_views'].mean(0),z['prediction'],atol=1e-6,rtol=1e-6)
    assert all(ledger[k]==4 for k in ['model_loads_attempted','model_loads_completed','contexts_attempted','contexts_completed','predicts_attempted','predicts_completed'])
    assert ledger['views_charged']==ledger['views_completed']==32
    for serial,parallel in [('serial_P','parallel_P'),('serial_single','parallel_single')]:
        x=np.load(folder/(serial+'.npz'));y=np.load(folder/(parallel+'.npz'))
        assert all(np.allclose(x[key],y[key],atol=1e-5,rtol=1e-5) for key in ['prediction','raw_views'])
    old=np.load(ROOT/'reports/rna_feature_adaptation_round16_20261027/widths/P_chunk/prediction.npz')['prediction']
    new=np.load(folder/'serial_P.npz')['prediction'];assert np.allclose(old,new,atol=1e-5,rtol=1e-5)
    decision=json.loads((folder/'decision.json').read_text(encoding='utf-8'));frozen=json.loads((CFG/'background_frozen.json').read_text(encoding='utf-8'))
    workers=2 if decision['parallel_pair_seconds']<=decision['serial_pair_seconds']/1.1 else 1
    assert workers==frozen['workers'] and frozen['context_attempt_cap']==299700 and frozen['view_cap']==2397600
    assert not (OUT/'background').exists()
    write(destination/'admission.json',{'status':'MODEL_INTERFACE_NUMERICS_REVIEWED_HOST_PEAK_UNKNOWN','model_numeric_checks_passed':True,
      'additional_technical_model_calls':0,'inherited_technical_ledger':ledger,'workers':workers,
      'peak_technical_host_RSS_GiB':None,'reason_host_unknown':'original sampler observed Windows venv redirector parents, not their Python descendants',
      'original_parent_only_RSS_GiB':decision['combined_peak_RSS_GiB'],'observed_device_peak_GiB':decision['max_gpu_GiB'],
      'host_resource_admission':'background controller includes descendants and enforces20GiB from startup; prior full-host peak is not claimed',
      'background_attempts_before_start':0,'background_context_cap':299700,'original_failed_run_preserved':True,'no_scientific_score_used':True})
    Path(a.output).write_text('status\nMODEL_NUMERICS_REVIEWED_RESOURCE_METERING_READY\n',encoding='utf-8')


if __name__=='__main__':main()
