"""Fixed-capacity, train-only M/R fit followed by one budgeted query prediction."""
import time
import numpy as np
from .common import Budget,write
from .model import build_predictor
from .objectives import ranknet_tensor,valid_pairs
from .spec import GRID


def fit_predict(x_train,y_train,x_query,objective,grid_index,seed,folder,train_indices,query_indices):
    import torch
    from sklearn.preprocessing import StandardScaler
    started=time.perf_counter();cpu=time.process_time();budget=Budget();unit=str(folder)
    folder.mkdir(parents=True,exist_ok=False)
    budget.reserve('mlp_fits',unit);budget.reserve('mlp_training_forwards',unit,1200);budget.reserve('mlp_training_exposures',unit,153600)
    x=np.asarray(x_train,np.float32);y=np.asarray(y_train,np.float64)
    assert x.shape==(len(y),48) and len(y)>=128 and np.isfinite(x).all() and np.isfinite(y).all()
    if np.ptp(y)==0:raise ValueError('constant_train_target')
    t=time.perf_counter();scaler=StandardScaler().fit(x)
    xt=torch.as_tensor(scaler.transform(x),dtype=torch.float32,device='cuda')
    mean=float(y.mean()) if objective=='M' else None;std=float(y.std(ddof=0)) if objective=='M' else None
    yt=torch.as_tensor((y-mean)/std,dtype=torch.float32,device='cuda') if objective=='M' else None
    torch.cuda.synchronize();preprocessing=time.perf_counter()-t
    torch.manual_seed(seed);t=time.perf_counter();net=build_predictor().to(device='cuda',dtype=torch.float32);torch.cuda.synchronize()
    construction=time.perf_counter()-t
    assert sum(p.numel() for p in net.parameters())==14593 and net[2].p==.1
    initial={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    np.savez(folder/'initial_parameters.npz',**initial)
    torch.manual_seed(seed+20_000_000);generator=np.random.default_rng(seed+10_000_000)
    setting=GRID[grid_index]
    optimizer=torch.optim.AdamW(net.parameters(),lr=setting['lr'],weight_decay=setting['weight_decay'],betas=(.9,.999),eps=1e-8)
    schedule=np.empty((1200,128),np.int32);seen=np.zeros(len(y)*(len(y)-1)//2,bool) if objective=='R' else None
    rng=[];trace=[];forward_calls=0;dropout_calls=0;pairs_presented=0;zero_steps=0;clipped=0;pair_seconds=0.
    def before_forward(module,args):
        nonlocal forward_calls
        assert module.training and args[0].shape==(128,48);forward_calls+=1
    def before_dropout(module,args):
        nonlocal dropout_calls
        assert module.training and module.p==.1 and args[0].shape==(128,128)
        dropout_calls+=1;rng.append(torch.cuda.get_rng_state().cpu().numpy().copy())
    h=net.register_forward_pre_hook(before_forward);dh=net[2].register_forward_pre_hook(before_dropout)
    net.train();t=time.perf_counter();tcpu=time.process_time()
    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
    for step in range(1200):
        rows=generator.choice(len(y),128,replace=False);schedule[step]=rows
        optimizer.zero_grad(set_to_none=True);s=net(xt[rows]).reshape(-1);pairs=None
        if objective=='M':loss=torch.mean((s-yt[rows])**2)
        else:
            pt=time.perf_counter();loss,pairs=ranknet_tensor(s,y[rows]);left,right,_=valid_pairs(y[rows])
            a=np.minimum(rows[left],rows[right]);b=np.maximum(rows[left],rows[right])
            seen[a*len(y)-a*(a+1)//2+b-a-1]=True
            pairs_presented+=pairs;zero_steps+=int(pairs==0);pair_seconds+=time.perf_counter()-pt
        if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite_loss')
        loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True));optimizer.step()
        clipped+=int(norm>5.)
        trace.append({'update':step+1,'loss':float(loss.detach()),'gradient_norm_before_clip':norm,'valid_pairs':pairs})
        if (step+1)%100==0:
            budget.check();write(folder/'progress.json',{'updates':step+1,'training_forwards':forward_calls,'pairs_presented':pairs_presented})
    end.record();torch.cuda.synchronize();training=time.perf_counter()-t;training_cpu=time.process_time()-tcpu
    assert forward_calls==dropout_calls==1200 and all(float(v['step'])==1200 for v in optimizer.state.values())
    h.remove();dh.remove();net.eval()
    final={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    if not all(np.isfinite(v).all() for v in final.values()):raise FloatingPointError('nonfinite_parameters')
    t=time.perf_counter()
    np.savez(folder/'final_parameters.npz',**final)
    np.savez_compressed(folder/'training_arrays.npz',train_indices=train_indices,query_indices=query_indices,
        schedule=schedule,dropout_cuda_rng=np.stack(rng),x_mean=scaler.mean_,x_scale=scaler.scale_,
        target_stats=np.array([mean,std]) if objective=='M' else np.empty(0),
        seen_pairs_packed=np.packbits(seen) if seen is not None else np.empty(0,np.uint8))
    write(folder/'training_trace.json',trace)
    state={'objective':objective,'grid_index':grid_index,'seed':seed,'updates':1200,
        'parameters':{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},'optimizer':optimizer.state_dict(),
        'x_mean':scaler.mean_,'x_scale':scaler.scale_,'target_mean':mean,'target_std':std,
        'train_indices':np.asarray(train_indices),'query_indices':np.asarray(query_indices)}
    torch.save(state,folder/'fitted_state.pt');state_save=time.perf_counter()-t
    budget.complete('mlp_fits',unit);budget.complete('mlp_training_forwards',unit,1200);budget.complete('mlp_training_exposures',unit,153600)
    budget.reserve('mlp_predicts',unit);t=time.perf_counter()
    query=torch.as_tensor(scaler.transform(np.asarray(x_query,np.float32)),dtype=torch.float32,device='cuda')
    with torch.inference_mode():raw=net(query).reshape(-1).cpu().numpy()
    torch.cuda.synchronize();prediction_seconds=time.perf_counter()-t
    prediction=raw*std+mean if objective=='M' else raw.copy()
    if not np.isfinite(prediction).all():raise FloatingPointError('nonfinite_prediction')
    budget.complete('mlp_predicts',unit)
    np.savez(folder/'prediction.npz',canonical_index=query_indices,prediction=prediction,raw_network_score=raw)
    result={'status':'COMPLETE','objective':objective,'grid_index':grid_index,'fit_seed':seed,'parameters':14593,
        'updates':1200,'training_forwards':forward_calls,'sequence_exposures':153600,'dropout_calls':dropout_calls,
        'valid_pair_presentations':pairs_presented if objective=='R' else None,'distinct_pairs':int(seen.sum()) if seen is not None else None,
        'zero_pair_steps':zero_steps if objective=='R' else None,'clipped_steps':clipped,
        'preprocessing_seconds':preprocessing,'construction_transfer_seconds':construction,'training_seconds':training,
        'training_CPU_seconds':training_cpu,'training_CUDA_ms':begin.elapsed_time(end),'R_pair_seconds':pair_seconds if objective=='R' else None,
        'state_save_seconds':state_save,'prediction_seconds':prediction_seconds,
        'complete_cell_seconds':time.perf_counter()-started,'CPU_body_seconds':time.process_time()-cpu}
    write(folder/'result.json',result)
    del net,optimizer,xt,yt,s,loss
    return prediction,result
