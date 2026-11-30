"""One bounded synthetic model action per fresh process."""
from __future__ import annotations

import time
PROCESS_START = time.perf_counter()
import argparse, importlib.metadata, json, os, resource, sys, traceback
from pathlib import Path
import numpy as np

from .objectives import ranknet_array, ranknet_tensor, valid_pairs


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def configure():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    return torch


def model_graph(torch):
    from .model import build_predictor
    before=time.perf_counter()
    net=build_predictor().to(device='cuda',dtype=torch.float32)
    torch.cuda.synchronize()
    assert sum(p.numel() for p in net.parameters())==14593
    assert net[2].p==0.1
    return net,time.perf_counter()-before


def numpy_weights(net):
    return {k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}


def limits_check(torch, deadline):
    import psutil
    if time.time()>=deadline:raise TimeoutError('whole-task deadline')
    if psutil.Process().memory_info().rss>16*2**30:raise MemoryError('host RSS cap')
    if torch.cuda.max_memory_reserved()>8*2**30:raise MemoryError('VRAM cap')


def gradient_checks(torch,out,counters):
    cases=[
        ('ordered',[0.,1.],[0.,1.]),
        ('swapped',[1.,0.],[1.,0.]),
        ('part_tie',[0.,1.,2.],[1.,1.,2.]),
        ('all_tie',[1.,2.],[4.,4.]),
        ('near_tie',[0.,1.],[1.,1.+1e-13]),
        ('wrong_order',[1.,0.],[0.,1.]),
        ('large_margin',[1000.,-1000.],[0.,1.]),
        ('three_pairs',[-1.,0.,2.],[-3.,1.,4.]),
    ]
    rows=[]
    for name,values,labels in cases:
        counters['loss_autograd_attempts']+=1
        write(out/'counts.json',counters)
        scores=torch.nn.Parameter(torch.tensor(values,dtype=torch.float32,device='cuda'))
        optimizer=torch.optim.AdamW([scores],lr=.001,weight_decay=.01)
        loss,pairs=ranknet_tensor(scores,np.asarray(labels,dtype=np.float64))
        expected=ranknet_array(values,labels)
        assert pairs==expected['valid_pairs']
        assert np.isclose(float(loss.detach()),expected['loss'],atol=1e-5,rtol=1e-5)
        loss.backward()
        grad=scores.grad.detach().cpu().numpy().copy()
        assert np.isfinite(grad).all()
        row={'case':name,'values':values,'labels_float64':labels,'loss':float(loss.detach()),
             'numpy_loss':expected['loss'],'valid_pairs':pairs,'gradient':grad.tolist()}
        if name=='ordered':assert grad[0]>0 and grad[1]<0
        if name=='swapped':
            assert np.allclose(grad,rows[0]['gradient'][::-1],atol=1e-5,rtol=1e-5)
            assert np.isclose(row['loss'],rows[0]['loss'],atol=1e-5,rtol=1e-5)
        if name=='part_tie':assert pairs==2
        if name=='near_tie':assert pairs==1
        if name=='all_tie':
            assert pairs==0 and float(loss)==0 and np.all(grad==0)
            before=scores.detach().clone()
            optimizer.step()
            step=float(optimizer.state[scores]['step'])
            assert step==1 and torch.allclose(scores.detach(),before*(1-.001*.01),atol=1e-5,rtol=1e-5)
            assert not torch.equal(scores.detach(),before)
            row.update(adamw_step=step,after_adamw=scores.detach().cpu().tolist(),zero_gradient=True)
        rows.append(row)
        write(out/'loss_checks_partial.json',rows)
    return {'loss_checks':rows,'checks_complete':True}


def fit(torch,inputs,out,name,seed,counters,deadline):
    from sklearn.preprocessing import StandardScaler
    objective=name[0]
    arrays=np.load(inputs)
    x=np.asarray(arrays['x'][:1603],dtype=np.float32)
    y=np.asarray(arrays['y'][:1603],dtype=np.float64)
    clock=time.perf_counter();cpu=time.process_time()
    scaler=StandardScaler().fit(x)
    assert np.allclose(scaler.mean_,x.mean(0,dtype=np.float64),atol=1e-12,rtol=1e-12)
    xt=torch.as_tensor(scaler.transform(x),device='cuda',dtype=torch.float32)
    mean=float(y.mean()) if objective=='M' else None
    std=float(y.std(ddof=0)) if objective=='M' else None
    yt=torch.as_tensor((y-mean)/std,device='cuda',dtype=torch.float32) if objective=='M' else None
    torch.cuda.synchronize()
    preprocess_wall=time.perf_counter()-clock;preprocess_cpu=time.process_time()-cpu
    torch.manual_seed(seed)
    net,construct_wall=model_graph(torch)
    np.savez(out/'initial_parameters.npz',**numpy_weights(net))
    torch.manual_seed(seed+20_000_000)
    generator=np.random.default_rng(seed+10_000_000)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    schedule=np.empty((1200,128),np.int32)
    seen=np.zeros(1603*1602//2,bool) if objective=='R' else None
    trace=[];rng=[];dropout_calls=0;forwards=0;pair_exposures=0;zero_steps=0;clipped=0
    pair_wall=0.;pair_cpu=0.;save_wall=0.;pair_events=[]
    def before_forward(module,args):
        nonlocal forwards
        assert module.training and args[0].shape==(128,48)
        forwards+=1
        counters['training_forwards']+=1;counters['training_exposures']+=128
    def before_dropout(module,args):
        nonlocal dropout_calls
        assert module.training and module.p==.1 and args[0].shape==(128,128)
        dropout_calls+=1
        rng.append(torch.cuda.get_rng_state().cpu().numpy().copy())
    h1=net.register_forward_pre_hook(before_forward)
    h2=net[2].register_forward_pre_hook(before_dropout)
    net.train();train_start=time.perf_counter();train_cpu=time.process_time()
    event_start=torch.cuda.Event(enable_timing=True);event_end=torch.cuda.Event(enable_timing=True)
    event_start.record()
    for step in range(1200):
        limits_check(torch,deadline)
        rows=generator.choice(len(y),128,replace=False);schedule[step]=rows
        optimizer.zero_grad(set_to_none=True)
        scores=net(xt[rows]).reshape(-1)
        pairs=None
        if objective=='M':loss=torch.mean((scores-yt[rows])**2)
        else:
            t=time.perf_counter();c=time.process_time()
            e1=torch.cuda.Event(enable_timing=True);e2=torch.cuda.Event(enable_timing=True);e1.record()
            loss,pairs=ranknet_tensor(scores,y[rows])
            left,right,_=valid_pairs(y[rows])
            a=np.minimum(rows[left],rows[right]);b=np.maximum(rows[left],rows[right])
            seen[a*1603-a*(a+1)//2+b-a-1]=True
            e2.record();pair_events.append((e1,e2))
            pair_wall+=time.perf_counter()-t;pair_cpu+=time.process_time()-c
            pair_exposures+=pairs;zero_steps+=int(pairs==0)
        assert bool(torch.isfinite(loss))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        norm=float(norm);clipped+=int(norm>5.)
        trace.append({'update':step+1,'loss':float(loss.detach()),'gradient_norm_before_clip':norm,
                      'clipped':norm>5.,'valid_pairs':pairs})
        if (step+1)%100==0:
            torch.cuda.synchronize()
            t=time.perf_counter()
            torch.save({'update':step+1,'parameters':net.state_dict(),'optimizer':optimizer.state_dict()},out/f'checkpoint_{step+1:04d}.pt')
            save_wall+=time.perf_counter()-t
            write(out/'counts.json',counters)
            write(out/'progress.json',{'updates':step+1,'training_forwards':forwards,'pair_exposures':pair_exposures})
    event_end.record();torch.cuda.synchronize()
    train_wall=time.perf_counter()-train_start;training_cpu=time.process_time()-train_cpu
    h1.remove();h2.remove();net.eval()
    assert forwards==1200 and dropout_calls==1200
    assert all(float(s['step'])==1200 for s in optimizer.state.values())
    final=numpy_weights(net)
    assert all(np.isfinite(v).all() for v in final.values())
    np.savez(out/'final_parameters.npz',**final)
    np.savez(out/'training_arrays.npz',schedule=schedule,dropout_cuda_rng=np.stack(rng),
             seen_pairs_packed=np.packbits(seen) if seen is not None else np.empty(0,np.uint8),
             x_mean=scaler.mean_,x_scale=scaler.scale_,
             target_stats=np.array([mean,std],dtype=float) if mean is not None else np.empty(0))
    write(out/'training_trace.json',trace)
    state={'objective':objective,'seed':seed,'parameters':{k:v.detach().cpu() for k,v in net.state_dict().items()},
           'optimizer':optimizer.state_dict(),'updates':1200,'x_mean':scaler.mean_,'x_scale':scaler.scale_,
           'target_mean':mean,'target_std':std,'architecture':[48,128,64,1],'grid':'C0'}
    t=time.perf_counter();torch.save(state,out/'fitted_state.pt');save_wall+=time.perf_counter()-t
    return {'objective':objective,'parameters':14593,'updates':1200,'training_forwards':forwards,
            'sequence_exposures':forwards*128,'dropout_calls':dropout_calls,'dropout_probability':.1,
            'valid_pair_presentations':pair_exposures if objective=='R' else None,
            'distinct_valid_pairs':int(seen.sum()) if seen is not None else None,
            'zero_pair_steps':zero_steps if objective=='R' else None,'gradient_clipped_steps':clipped,
            'gradient_clip_fraction':clipped/1200,'target_mean':mean,'target_std':std,
            'preprocessing_wall_seconds':preprocess_wall,'preprocessing_CPU_seconds':preprocess_cpu,
            'construction_transfer_wall_seconds':construct_wall,'training_wall_seconds':train_wall,
            'training_CPU_seconds':training_cpu,'training_CUDA_event_ms':event_start.elapsed_time(event_end),
            'R_pair_assembly_record_wall_seconds':pair_wall if objective=='R' else None,
            'R_pair_assembly_record_CPU_seconds':pair_cpu if objective=='R' else None,
            'R_pair_CUDA_event_intervals_ms':sum(a.elapsed_time(b) for a,b in pair_events) if objective=='R' else None,
            'checkpoint_and_state_save_wall_seconds':save_wall,
            'timing_note':'training includes checkpoint and instrumentation; CUDA event intervals include device idle gaps'}


def predict(torch,inputs,state_dir,out,query,counters):
    t=time.perf_counter()
    codes=np.load(inputs)['codes'][1603:].copy()
    if query=='single':codes=codes[:1]
    if query=='changed401':codes[:,0]=(codes[:,0]+1)%4
    x=np.eye(4,dtype=np.float32)[codes].reshape(len(codes),48)
    assert np.all(x.reshape(-1,12,4).sum(-1)==1)
    p12_wall=time.perf_counter()-t
    t=time.perf_counter()
    state=torch.load(state_dir/'fitted_state.pt',map_location='cpu',weights_only=False)
    load_wall=time.perf_counter()-t
    before_mean=state['x_mean'].copy();before_scale=state['x_scale'].copy()
    net,construction_wall=model_graph(torch)
    t=time.perf_counter();net.load_state_dict(state['parameters'],strict=True);net.eval()
    torch.cuda.synchronize();restore_wall=time.perf_counter()-t
    t=time.perf_counter()
    xt=torch.as_tensor((x-state['x_mean'])/state['x_scale'],device='cuda',dtype=torch.float32)
    torch.cuda.synchronize();input_transfer_wall=time.perf_counter()-t
    calls=[]
    h=net.register_forward_pre_hook(lambda module,args:calls.append((len(args[0]),module.training)))
    event_start=torch.cuda.Event(enable_timing=True);event_end=torch.cuda.Event(enable_timing=True)
    t=time.perf_counter();event_start.record()
    counters['inference_forwards']+=1
    with torch.inference_mode():raw=net(xt).reshape(-1)
    event_end.record();torch.cuda.synchronize()
    resident_wall=time.perf_counter()-t
    raw=raw.cpu().numpy()
    prediction=raw*state['target_std']+state['target_mean'] if state['objective']=='M' else raw.copy()
    assert len(calls)==1 and calls[0]==(len(codes),False)
    assert np.isfinite(prediction).all()
    assert np.array_equal(before_mean,state['x_mean']) and np.array_equal(before_scale,state['x_scale'])
    h.remove()
    t=time.perf_counter()
    np.savez(out/'prediction.npz',prediction=prediction,raw_network_score=raw,x=x,
             x_mean=state['x_mean'],x_scale=state['x_scale'],
             target_stats=np.array([state['target_mean'],state['target_std']],dtype=float) if state['objective']=='M' else np.empty(0))
    output_wall=time.perf_counter()-t
    return {'objective':state['objective'],'query':query,'rows':len(codes),'inference_forwards':1,
            'P12_assembly_wall_seconds':p12_wall,'state_file_load_wall_seconds':load_wall,
            'construction_transfer_wall_seconds':construction_wall,'state_restore_wall_seconds':restore_wall,
            'input_transform_transfer_wall_seconds':input_transfer_wall,'resident_forward_wall_seconds':resident_wall,
            'resident_forward_CUDA_ms':event_start.elapsed_time(event_end),'prediction_output_wall_seconds':output_wall,
            'training_statistics_unchanged':True,'query_labels_accepted':False,
            'output_unit':'original synthetic label scale' if state['objective']=='M' else 'ranking score; no energy unit'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['loss','fit','predict'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--inputs',required=True)
    p.add_argument('--name');p.add_argument('--state');p.add_argument('--query');p.add_argument('--limits',required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    counters={'training_forwards':0,'training_exposures':0,'inference_forwards':0,'loss_autograd_attempts':0}
    before_cpu=time.process_time()
    try:
        limits=json.loads(Path(a.limits).read_text())
        setup=time.perf_counter();torch=configure();setup_wall=time.perf_counter()-setup
        limits_check(torch,limits['task_deadline_unix'])
        if a.mode=='loss':result=gradient_checks(torch,out,counters)
        elif a.mode=='fit':result=fit(torch,Path(a.inputs),out,a.name,limits['training_seed'],counters,limits['task_deadline_unix'])
        else:result=predict(torch,Path(a.inputs),Path(a.state),out,a.query,counters)
        limits_check(torch,limits['task_deadline_unix'])
        result.update(status='COMPLETE',setup_import_cuda_wall_seconds=setup_wall,
                      process_wall_seconds=time.perf_counter()-PROCESS_START,CPU_seconds=time.process_time()-before_cpu,
                      host_peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                      GPU_peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                      GPU_peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                      precision='FP32; deterministic algorithms; AMP/TF32 off',pid=os.getpid())
        write(out/'result.json',result)
    except BaseException as exc:
        write(out/'failure.json',{'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
        raise
    finally:write(out/'counts.json',counters)


if __name__=='__main__':main()
