"""One formal development, replay or endpoint action in a bounded process."""
import time
PROCESS_START=time.perf_counter()
from pathlib import Path
import argparse,gc,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.p12_ranking_round14_20261026_execution.common import REPORT,Budget,frame,split,read,write,p12,score,persist


def configure(deterministic=True):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(deterministic)
    torch.cuda.init();torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    return torch


def equal_npz(a,b,tolerance=False):
    a=np.load(a);b=np.load(b);assert a.files==b.files
    assert all(np.allclose(a[k],b[k],atol=1e-5,rtol=1e-5) if tolerance else np.array_equal(a[k],b[k]) for k in a.files)


def gpu(seed,role):
    from sklearn.preprocessing import StandardScaler
    from scripts.reproduction.p12_ranking_round14_20261026_execution.kernel import fit_predict
    from scripts.reproduction.p12_ranking_round14_20261026_execution.selection import select_inner
    torch=configure();df=frame();x=np.load(REPORT/'inputs/P12.npy');y=df.gbsa.to_numpy(float);s=split(seed)
    train=np.array(s['train']);test=np.array(s['test']);budget=Budget();setup=time.perf_counter()-PROCESS_START
    costs={'seed':seed,'role':role,'setup_common_wall_seconds':setup,'objectives':{}}
    root=REPORT/'fit_states'/role/str(seed)
    for objective in ['M','R']:
        started=time.perf_counter();records=[];cells=[]
        for g in range(4):
            for f,fold in enumerate(s['inner']):
                a=np.array(fold['train']);b=np.array(fold['validation']);folder=root/objective/f'C{g}_fold{f}'
                pred,cost=fit_predict(x[a],y[a],x[b],objective,g,seed*10+f+1,folder,a,b)
                records.append({'grid_index':g,'fold':f,'status':'COMPLETE','spearman':score(y[b],pred),'state_folder':str(folder.relative_to(ROOT))})
                cells.append(folder)
        selected,means=select_inner(records)
        pred,cost=fit_predict(x[train],y[train],x[test],objective,selected,seed*10,root/objective/'final',train,test)
        selection={'seed':seed,'objective':objective,'records':records,'selected_grid_index':selected,'inner_means':means}
        write(root/objective/'selection.json',selection)
        if role=='main':persist(df,seed,objective,pred,{'selected_grid_index':selected,'inner_mean_spearman':means[selected]})
        else:
            original=REPORT/'fit_states/main'/str(seed)/objective
            assert read(original/'selection.json')['selected_grid_index']==selected
            for folder in cells+[root/objective/'final']:
                before=original/folder.name
                equal_npz(before/'final_parameters.npz',folder/'final_parameters.npz',True)
                equal_npz(before/'prediction.npz',folder/'prediction.npz',True)
                equal_npz(before/'training_arrays.npz',folder/'training_arrays.npz')
        if objective=='R':
            for folder in cells+[root/objective/'final']:
                matched=root/'M'/folder.name
                equal_npz(matched/'initial_parameters.npz',folder/'initial_parameters.npz')
                a=np.load(matched/'training_arrays.npz');b=np.load(folder/'training_arrays.npz')
                for key in ['schedule','dropout_cuda_rng','x_mean','x_scale']:assert np.array_equal(a[key],b[key])
        costs['objectives'][objective]={'complete_private_wall_seconds':time.perf_counter()-started,'selected_grid_index':selected}
        print(role,seed,objective,'13 complete fits',flush=True)
    torch.use_deterministic_algorithms(False)
    import joblib
    from scripts.reproduction.tabicl_round10_20261025.model import Runtime,Recorder,fitted_state
    from scripts.reproduction.ernie_round13_B_recovery1_20261026.tabicl import stats
    started=time.perf_counter();runtime=Runtime();model=runtime.estimator(seed);unit=f'{role}_{seed}_T'
    budget.reserve('T_contexts',unit)
    with torch.inference_mode():model.fit(x[train],y[train])
    budget.complete('T_contexts',unit)
    tfolder=REPORT/'T_states'/role/str(seed);tfolder.mkdir(parents=True,exist_ok=False)
    model.save(tfolder/'estimator.pkl',save_model_weights=False,save_training_data=True,save_kv_cache=False)
    joblib.dump(fitted_state(model,seed,train,test),tfolder/'fitted_state.joblib',compress=3)
    before=stats(model);recorder=Recorder(model)
    budget.reserve('T_predicts',unit);budget.reserve('T_views',unit,8)
    with torch.inference_mode():prediction,views=recorder.predict(x[test],True)
    budget.complete('T_predicts',unit);budget.complete('T_views',unit,8)
    assert all(np.array_equal(v,stats(model)[k]) for k,v in before.items())
    np.savez(tfolder/'views.npz',prediction=prediction,**views)
    if role=='main':persist(df,seed,'T',prediction)
    else:
        baseline=np.load(REPORT/'T_states/main'/str(seed)/'views.npz')['prediction']
        assert np.allclose(prediction,baseline,atol=1e-4,rtol=1e-5),'fixed_T_context_replay'
    recorder.close();costs['T_private_wall_seconds']=time.perf_counter()-started
    costs['process_wall_seconds']=time.perf_counter()-PROCESS_START
    costs['GPU_peak_allocated_GiB']=torch.cuda.max_memory_allocated()/2**30
    costs['GPU_peak_reserved_GiB']=torch.cuda.max_memory_reserved()/2**30
    write(REPORT/'resources'/f'{role}_{seed}_GPU_body.json',costs)


def trees(seed):
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import rankdata
    from scripts.reproduction.refresh_benchmark_20261021 import make_model
    import joblib
    df=frame();y=df.gbsa.to_numpy(float);s=split(seed);train=np.array(s['train']);test=np.array(s['test']);budget=Budget()
    mats={'XGB':'P12','CatBoost':'PE','RF':'PKE'};bundle={};predictions={};costs={}
    for arm,key in mats.items():
        matrix=np.load(REPORT/'inputs'/(key+'.npy'));t=time.perf_counter()
        active=np.flatnonzero(np.ptp(matrix[train],axis=0)>1e-10)
        scaler=StandardScaler().fit(matrix[train][:,active]);x=scaler.transform(matrix[train][:,active]);q=scaler.transform(matrix[test][:,active])
        preprocessing=time.perf_counter()-t;unit=f'{seed}_{arm}'
        model=make_model(arm,seed);budget.reserve('tree_fits',unit);t=time.perf_counter();model.fit(x,y[train]);fitting=time.perf_counter()-t;budget.complete('tree_fits',unit)
        budget.reserve('tree_predicts',unit);t=time.perf_counter();prediction=model.predict(q);prediction_seconds=time.perf_counter()-t;budget.complete('tree_predicts',unit)
        predictions[arm]=prediction;persist(df,seed,arm,prediction)
        bundle[arm]={'model':model,'scaler':scaler,'active':active,'train':train,'test':test,'feature_key':key}
        costs[arm]={'preprocessing_seconds':preprocessing,'fit_seconds':fitting,'prediction_seconds':prediction_seconds}
    fusion=sum(rankdata(predictions[k])/len(test) for k in mats)/3;persist(df,seed,'F_EQ',fusion)
    folder=REPORT/'tree_states';folder.mkdir(exist_ok=True);joblib.dump(bundle,folder/f'{seed}.joblib',compress=3)
    write(REPORT/'resources'/f'{seed}_tree_components.json',costs)


def deploy(seed,arm,size):
    import torch
    torch=configure(arm!='T');budget=Budget();q=read(REPORT/'queries'/f'{seed}_{size}.json')
    x=p12(q['sequences']);unit=f'timing_{seed}_{arm}_{size}';folder=REPORT/'timing_predictions';folder.mkdir(exist_ok=True)
    if arm in ['M','R']:
        from scripts.reproduction.p12_ranking_round14_20261026_execution.model import build_predictor
        state=torch.load(REPORT/'fit_states/main'/str(seed)/arm/'final/fitted_state.pt',map_location='cpu',weights_only=False)
        net=build_predictor().to(device='cuda',dtype=torch.float32);net.load_state_dict(state['parameters'],strict=True);net.eval()
        matrix=torch.as_tensor((x-state['x_mean'])/state['x_scale'],device='cuda',dtype=torch.float32)
        budget.reserve('mlp_predicts',unit);t=time.perf_counter()
        with torch.inference_mode():raw=net(matrix).reshape(-1).cpu().numpy()
        torch.cuda.synchronize();resident=time.perf_counter()-t;budget.complete('mlp_predicts',unit)
        prediction=raw*state['target_std']+state['target_mean'] if arm=='M' else raw
        baseline=np.load(REPORT/'fit_states/main'/str(seed)/arm/'final/prediction.npz')['prediction'][:size]
        assert np.allclose(prediction,baseline,atol=1e-5,rtol=1e-5)
    else:
        from scripts.reproduction.tabicl_round10_20261025.model import Runtime,Recorder
        from scripts.reproduction.ernie_round13_B_recovery1_20261026.tabicl import stats
        runtime=Runtime();model=runtime.cls.load(REPORT/'T_states/main'/str(seed)/'estimator.pkl');before=stats(model);recorder=Recorder(model)
        budget.reserve('T_predicts',unit);budget.reserve('T_views',unit,8);t=time.perf_counter()
        with torch.inference_mode():prediction,views=recorder.predict(x,True)
        torch.cuda.synchronize();resident=time.perf_counter()-t
        budget.complete('T_predicts',unit);budget.complete('T_views',unit,8)
        assert all(np.array_equal(v,stats(model)[k]) for k,v in before.items())
        baseline=np.load(REPORT/'T_states/main'/str(seed)/'views.npz')['prediction'][:size]
        assert np.allclose(prediction,baseline,atol=1e-4,rtol=1e-5);recorder.close()
    np.savez(folder/(unit+'.npz'),canonical_index=q['canonical_index'],prediction=prediction)
    write(folder/(unit+'.json'),{'seed':seed,'arm':arm,'n_query':size,'resident_forward_seconds':resident,
          'process_wall_seconds':time.perf_counter()-PROCESS_START,'additional_fits':0})


def tree_replay(timing_seed=None):
    import joblib
    df=frame();budget=Budget()
    seeds=[timing_seed] if timing_seed is not None else list(range(151001,151031))+list(range(153001,153031))
    for seed in seeds:
        bundle=joblib.load(REPORT/'tree_states'/f'{seed}.joblib');s=split(seed)
        for size in ([1,401] if timing_seed is not None else [len(s['test'])]):
            ix=np.array(s['test'])[:size]
            for arm,b in bundle.items():
                matrix=np.load(REPORT/'inputs'/(b['feature_key']+'.npy'))
                unit=f'tree_{"timing" if timing_seed else "audit"}_{seed}_{arm}_{size}'
                budget.reserve('tree_predicts',unit);pred=b['model'].predict(b['scaler'].transform(matrix[ix][:,b['active']]));budget.complete('tree_predicts',unit)
                import pandas as pd
                original=pd.read_csv(REPORT/'cells'/f"{s['phase']}_{seed}_{arm}.csv",float_precision='round_trip')
                assert np.allclose(pred,original.prediction.to_numpy()[:size],atol=1e-10,rtol=1e-10)
                folder=REPORT/'tree_replays';folder.mkdir(exist_ok=True)
                np.savez(folder/(unit+'.npz'),canonical_index=ix,prediction=pred)
                write(folder/(unit+'.json'),{'status':'COMPLETE','seed':seed,'arm':arm,'n_query':size,
                    'timing':timing_seed is not None,'max_abs_difference':float(np.max(abs(pred-original.prediction.to_numpy()[:size])))})
        print('saved tree replay',seed,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['prepare','gpu','trees','deploy','tree_replay','tree_timing','audit']);p.add_argument('--seed',type=int);p.add_argument('--role',default='main');p.add_argument('--arm');p.add_argument('--size',type=int);a=p.parse_args()
    if a.mode=='prepare':
        from scripts.reproduction.p12_ranking_round14_20261026_execution.prepare import main as prepare
        prepare()
    elif a.mode=='gpu':gpu(a.seed,a.role)
    elif a.mode=='trees':trees(a.seed)
    elif a.mode=='deploy':deploy(a.seed,a.arm,a.size)
    elif a.mode=='tree_replay':tree_replay()
    elif a.mode=='tree_timing':tree_replay(a.seed)
    else:
        from scripts.reproduction.p12_ranking_round14_20261026_execution.audit import main as audit
        audit()


if __name__=='__main__':main()
