"""Frozen cold-feature accounting and eighteen complete deployment measurements."""
import json,os,subprocess,sys,time,io,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from .formal_fixed import ROOT,OUT,DEV,CFG,write
from scripts.reproduction.rna_feature_adaptation_round16_20261027.deployment_features import extract
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.process_accounting import NVML,execute
NUPACK='/home/hzeng/envs/nupack_env_py39/bin/python'


def structure_needed(columns,pnames):
    extra=[k for k in columns if k not in pnames]
    return any(k.startswith(('nupack_','ref_','topo_','state_','site_','pairmass_','access_','MS_')) for k in extra)


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='0';p=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'))
    folder=OUT/'cost';folder.mkdir();frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv');groups=json.loads((OUT/'groups.json').read_text(encoding='utf-8'));P=groups['P_columns']
    ledger={'E2E_predicts_attempted':0,'E2E_predicts_completed':0,'logical_views_charged':0,'logical_views_completed':0,'new_contexts':0,'NUPACK_pairs':0,'NUPACK_full_MFE':0,'NUPACK_local_MFE':0,'NUPACK_structure_probability':0}
    write(folder/'call_ledger.json',ledger);asset=None
    choices={seed:json.loads((DEV/'seeds'/str(seed)/'feature_selection.json').read_text())['selected_columns'] for seed in p['random_seeds']+p['group_seeds']}
    if any(structure_needed(cols,P) for cols in choices.values()):
        asset=folder/'cold_structure_asset';request=folder/'asset_request.json';write(request,{'sequences':frame.Sequence.tolist()})
        subprocess.run([NUPACK,str(ROOT/'scripts/reproduction/rna_feature_adaptation_round16_20261027/cold_structure.py'),'--request',str(request),'--destination',str(asset),'--cached-raw'],check=True)
        q=json.loads((asset/'complete.json').read_text());ledger['NUPACK_local_MFE']+=q['calls']['local_MFE'];ledger['NUPACK_structure_probability']+=q['calls']['structure_probability'];write(folder/'call_ledger.json',ledger)
    physical=json.loads((ROOT/'reports/rna_feature_adaptation_round16_20261027/raw_structure_complete.json').read_text())['wall_seconds']
    asset_seconds=json.loads((asset/'complete.json').read_text())['wall_seconds'] if asset is not None else 0.
    cache={};cold=[];runtime_cost=max(json.loads((DEV/f'runtime_gpu{i}.json').read_text())['process_start_to_ready_seconds'] for i in [0,1])
    metrics=pd.read_csv(OUT/'all_metrics_per_seed.csv');cold_P_start=time.perf_counter();extract(frame.Sequence,P);P_seconds=time.perf_counter()-cold_P_start
    for seed,cols in choices.items():
        if time.time()>p['deadline_unix']:raise TimeoutError('24h_cost_phase')
        key=tuple(cols);needed=structure_needed(cols,P)
        if key not in cache:
            t=time.perf_counter();extract(frame.Sequence,cols,asset if needed else None);cache[key]=time.perf_counter()-t
        sub=metrics[(metrics.seed==seed)&metrics.unit.isin(['T0','TF','A0'])].set_index('unit')
        base=runtime_cost+P_seconds+float(sub.loc['T0','cost_context_seconds'])+float(sub.loc['T0','cost_prediction_seconds'])
        for arm in ['T0','TF','A0']:
            if arm=='T0':total=base;feature=P_seconds
            elif arm=='TF':
                feature=cache[key]+(physical+asset_seconds if needed else 0.)
                context=sub.loc['TF','cost_context_seconds'];prediction=sub.loc['TF','cost_prediction_seconds']
                if not np.isfinite(context):context=sub.loc['T0','cost_context_seconds'];prediction=sub.loc['T0','cost_prediction_seconds']
                total=runtime_cost+feature+float(context)+float(prediction)
            else:
                actual=json.loads((DEV/'seeds'/str(seed)/'A0_native/complete.json').read_text())['wall_seconds']
                total=runtime_cost+P_seconds+actual;feature=P_seconds
            cold.append({'seed':seed,'phase':'random' if seed in p['random_seeds'] else 'group','arm':arm,'feature_cold_seconds':feature,'cold_total_seconds':total,'matched_T0_cold_seconds':base,'cold_ratio_to_T0':total/base,'physical_extraction_not_divided_by_seed_count':True,'model_runtime_loading_not_amortized':True})
    pd.DataFrame(cold).to_csv(folder/'cold_cost_per_seed.csv',index=False)
    nvml=NVML();import ctypes
    nvml.handle=ctypes.c_void_p();assert nvml.lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(nvml.handle))==0
    e2e=[]
    for seed in p['timing_seeds']:
        sf=DEV/'seeds'/str(seed);sp=json.loads((sf/'split.json').read_text());test=np.array(sp['test']);db=sqlite3.connect(sf/'predictions.sqlite')
        for arm in ['T0','TF','A0']:
            cols=choices[seed] if arm=='TF' else P
            state=sf/'A0_native/full_D_fitted.pkl' if arm=='A0' else sf/'states'/(arm+'.pkl')
            if arm=='TF' and not state.exists():state=sf/'states/T0.pkl'
            for n in [1,len(test)]:
                case=folder/f'e2e_{seed}_{arm}_{n}';case.mkdir();indices=test[:n]
                request={'sequences':frame.Sequence.iloc[indices].tolist(),'columns':cols,'state_path':str(state),'canonical_indices':indices.tolist()};write(case/'request.json',request)
                begin=time.perf_counter()
                if structure_needed(cols,P):
                    subprocess.run([NUPACK,str(ROOT/'scripts/reproduction/rna_feature_adaptation_round16_20261027/cold_structure.py'),'--request',str(case/'request.json'),'--destination',str(case/'structure')],check=True)
                    q=json.loads((case/'structure/complete.json').read_text());ledger['NUPACK_pairs']+=q['calls']['pairs'];ledger['NUPACK_full_MFE']+=q['calls']['full_MFE'];ledger['NUPACK_local_MFE']+=q['calls']['local_MFE'];ledger['NUPACK_structure_probability']+=q['calls']['structure_probability']
                    request['structure_folder']=str(case/'structure');write(case/'request.json',request)
                ledger['E2E_predicts_attempted']+=1;ledger['logical_views_charged']+=8;write(folder/'call_ledger.json',ledger)
                result=execute([sys.executable,'-m','scripts.reproduction.rna_round16_24h_r1_20261027.e2e_predict','--request',str(case/'request.json'),'--destination',str(case/'endpoint')],case/'endpoint.log',ROOT,max(.1,p['deadline_unix']-time.time()),True,nvml)
                wall=time.perf_counter()-begin;write(case/'resources.json',result)
                if result['returncode'] or result['failure']:raise RuntimeError('failed_'+case.name)
                ledger['E2E_predicts_completed']+=1;ledger['logical_views_completed']+=8;write(folder/'call_ledger.json',ledger)
                prediction=np.load(case/'endpoint/prediction.npz')['prediction'];expected=np.load(io.BytesIO(db.execute('SELECT prediction FROM units WHERE unit=?',(arm,)).fetchone()[0]))['prediction'][:n]
                if n==len(test):assert np.allclose(prediction,expected,atol=1e-5,rtol=1e-5)
                e2e.append({'seed':seed,'arm':arm,'n_query':n,'full_end_to_end_seconds':wall,'within_60_seconds':wall<=60,'includes_environment_switch_structure_extraction_state_restore_and_8views':True})
        db.close()
    assert ledger['E2E_predicts_completed']==18 and ledger['NUPACK_pairs']<=1206 and ledger['NUPACK_full_MFE']<=1206 and ledger['NUPACK_local_MFE']<=6420 and ledger['NUPACK_structure_probability']<=3210
    pd.DataFrame(e2e).to_csv(folder/'end_to_end.csv',index=False);write(folder/'complete.json',{'status':'COMPLETE_COST_MEASUREMENTS','ledger':ledger,'cold_feature_pipeline':'shared full fold generation counted once in each cold deployment cost, never divided by60; selected summary pipeline measured independently of labels','component_inclusions':'cold totals include measured full-table physical fold generation, reference/local structure asset when required, selected feature assembly, runtime loading, current context and prediction; components must not be added again'})


if __name__=='__main__':main()
