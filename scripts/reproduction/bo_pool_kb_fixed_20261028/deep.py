"""Five independently initialized fixed-capacity MSE members with real-label validation."""
import random,time
import numpy as np
import torch
from torch import nn
from .common import seed32,validation_positions,write

def network(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    return nn.Sequential(nn.Linear(48,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)).cuda()

def scaler(y):
    mean=float(np.mean(y));std=float(np.std(y));return mean,std if std>0 else 1.

class Ensemble:
    def __init__(self,models,scales):self.models=models;self.scales=scales
    def predict(self,x,folder,ledger):
        started_unix=time.time();start=time.perf_counter();cpu=time.process_time();t=torch.as_tensor(x,device='cuda',dtype=torch.float32);values=[]
        event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True);event0.record()
        ledger.add('ensemble_predictions_attempted')
        with torch.inference_mode():
            for model,(mean,std) in zip(self.models,self.scales):
                ledger.add('member_predictions_attempted');model.eval()
                values.append(model(t).flatten().cpu().numpy().astype(float)*std+mean)
        event1.record();torch.cuda.synchronize();out=np.asarray(values);assert out.shape==(5,len(x)) and np.isfinite(out).all()
        cost={'started_unix':started_unix,'finished_unix':time.time(),'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,'member_forwards':5,'CUDA_event_elapsed_ms':float(event0.elapsed_time(event1))}
        folder.mkdir(parents=True,exist_ok=False);np.savez_compressed(folder/'predictions.npz',members=out)
        write(folder/'cost.json',cost);ledger.add('ensemble_predictions_completed');ledger.event('ensemble_predict',folder,cost);return out,cost

def fit_real(real_x,real_y,real_indices,seed,folder,ledger):
    pseudo_x=np.empty((0,48),np.float32);pseudo_y=np.empty(0,float)
    started_unix=time.time();start=time.perf_counter();cpu=time.process_time();folder.mkdir(parents=True,exist_ok=False)
    assert len(real_x)==len(real_y)==len(real_indices) and len(pseudo_x)==len(pseudo_y)
    f,v=validation_positions(len(real_y),seed);select_scale=scaler(real_y[f]);final_scale=scaler(real_y)
    write(folder/'training_contract.json',{'real_indices':np.asarray(real_indices).tolist(),'validation_positions':v.tolist(),
      'fitting_positions':f.tolist(),'pseudo_rows':len(pseudo_y),'selection_scale_real_F_only':select_scale,
      'final_scale_real_known_only':final_scale,'pseudo_never_in_validation':True,'seed_mappings':[
        {'member':m,'initialization_uint32':seed32(seed,10,m),'selection_shuffle_uint32':seed32(seed,11,m),
         'refit_shuffle_uint32':seed32(seed,12,m)} for m in range(5)]})
    np.savez_compressed(folder/'training_inputs.npz',real_X=real_x,real_y=real_y,real_indices=real_indices,
      pseudo_X=pseudo_x,pseudo_y=pseudo_y)
    models=[];scales=[];records=[]
    ledger.add('ensemble_fits_attempted')
    for member in range(5):
        initial=seed32(seed,10,member);record={'member':member,'initial_seed':initial,'validation_MSE':[]}
        chosen=None
        for phase in ['selection','refit']:
            ledger.add('member_fits_attempted');ledger.add(phase+'_member_phases_attempted');clock=time.perf_counter();phase_cpu=time.process_time();orders=[]
            event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True);event0.record()
            model=network(initial);assert sum(p.numel() for p in model.parameters())==14593
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            mu,sig=select_scale if phase=='selection' else final_scale
            rows=f if phase=='selection' else np.arange(len(real_y))
            tx=np.concatenate([real_x[rows],pseudo_x]);ty=np.r_[real_y[rows],pseudo_y]
            x=torch.as_tensor(tx,device='cuda',dtype=torch.float32);y=torch.as_tensor((ty-mu)/sig,device='cuda',dtype=torch.float32)
            vx=torch.as_tensor(real_x[v],device='cuda',dtype=torch.float32)
            vy=torch.as_tensor(real_y[v],device='cuda',dtype=torch.float32)
            rng=np.random.default_rng(seed32(seed,11 if phase=='selection' else 12,member))
            epochs=100 if phase=='selection' else chosen;best=float('inf');stale=0;updates=0;exposures=0
            for epoch in range(1,epochs+1):
                ledger.check();model.train();permutation=rng.permutation(len(tx));orders.append(permutation.astype(np.int32))
                for begin in range(0,len(tx),64):
                    ledger.check();indices=torch.as_tensor(permutation[begin:begin+64],device='cuda')
                    optimizer.zero_grad(set_to_none=True);ledger.add('training_forwards',1,save=False);ledger.add('sequence_exposures',len(indices),save=False);prediction=model(x[indices]).flatten()
                    loss=torch.mean((prediction-y[indices])**2)
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite_training_loss')
                    ledger.add('new_backward_calls',1,save=False);loss.backward();ledger.add('optimizer_updates',1,save=False);optimizer.step();updates+=1;exposures+=len(indices)
                if phase=='selection':
                    model.eval()
                    ledger.add('validation_forwards',1,save=False)
                    with torch.inference_mode():value=float(torch.mean((model(vx).flatten()*sig+mu-vy)**2).item())
                    assert np.isfinite(value);record['validation_MSE'].append(value)
                    if value<best:best=value;chosen=epoch;stale=0
                    else:stale+=1
                    if stale>=10:break
            event1.record();torch.cuda.synchronize()
            np.savez_compressed(folder/f'member{member}_{phase}_schedule.npz',orders=np.stack(orders),batch_size=np.array(64))
            record[phase]={'epochs':epoch,'updates':updates,'sequence_exposures':exposures,
              'training_forwards':updates,'validation_forwards':epoch if phase=='selection' else 0,
              'wall_seconds':time.perf_counter()-clock,'CPU_seconds':time.process_time()-phase_cpu,'CUDA_event_elapsed_ms':float(event0.elapsed_time(event1)),
              'batch_size':64,'training_rows':len(tx),'last_batch_size':len(tx)%64 or 64}
            ledger.add('member_fits_completed');ledger.add(phase+'_member_phases_completed')
            if phase=='selection':
                record['selected_epoch']=chosen;del optimizer,model
        model.eval();models.append(model);scales.append(final_scale);records.append(record)
        write(folder/f'member{member}.json',record)
    torch.save({'state_dicts':[m.state_dict() for m in models],'scales':scales,'selected_epochs':[r['selected_epoch'] for r in records]},folder/'fitted_state.pt')
    cost={'started_unix':started_unix,'finished_unix':time.time(),'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,
      'selection_seconds':sum(r['selection']['wall_seconds'] for r in records),
      'refit_seconds':sum(r['refit']['wall_seconds'] for r in records),'members':5,'member_fit_phases':10,
      'pseudo_rows':len(pseudo_y)}
    write(folder/'cost.json',cost);ledger.add('ensemble_fits_completed');ledger.event('real_ensemble_fit',folder,cost);return Ensemble(models,scales),cost


def fit_fixed(real_x,real_y,real_indices,pseudo_x,pseudo_y,seed,epoch_source,folder,ledger):
    started_unix=time.time();start=time.perf_counter();cpu=time.process_time();folder.mkdir(parents=True,exist_ok=False)
    from .common import read,ROOT
    source=read(epoch_source/'training_contract.json')
    epochs=[read(epoch_source/f'member{i}.json')['selected_epoch'] for i in range(5)]
    scale=tuple(source['final_scale_real_known_only'])
    write(folder/'training_contract.json',{'role':'fixed_epoch','real_indices':np.asarray(real_indices).tolist(),
      'pseudo_rows':len(pseudo_y),'inherited_epochs':epochs,'epoch_source':str(epoch_source.relative_to(ROOT)),
      'fixed_scale_real_D_only':scale,'validation_performed':False,'validation_forwards':0,
      'real_y_dtype':str(np.asarray(real_y).dtype),'network_dtype':'float32',
      'refit_seed_uint32':[seed32(seed,12,i) for i in range(5)],'saved_before_model_calls':True})
    np.savez_compressed(folder/'training_inputs.npz',real_X=real_x,real_y=real_y,real_indices=real_indices,pseudo_X=pseudo_x,pseudo_y=pseudo_y)
    assert source['real_indices']==np.asarray(real_indices).tolist()
    assert all(1<=e<=100 for e in epochs) and np.allclose(scale,scaler(real_y),atol=1e-12,rtol=1e-12)
    models=[];records=[];mu,sig=scale
    ledger.add('ensemble_fits_attempted')
    tx=np.concatenate([real_x,pseudo_x]);ty=np.r_[real_y,pseudo_y]
    x=torch.as_tensor(tx,device='cuda',dtype=torch.float32);y=torch.as_tensor((ty-mu)/sig,device='cuda',dtype=torch.float32)
    for member,count in enumerate(epochs):
        ledger.add('member_fits_attempted');ledger.add('fixed_epoch_member_phases_attempted')
        clock=time.perf_counter();phase_cpu=time.process_time();model=network(seed32(seed,10,member))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        rng=np.random.default_rng(seed32(seed,12,member));orders=[];updates=0;exposures=0
        event0=torch.cuda.Event(enable_timing=True);event1=torch.cuda.Event(enable_timing=True);event0.record()
        model.train()
        for epoch in range(count):
            permutation=rng.permutation(len(tx));orders.append(permutation.astype(np.int32))
            for begin in range(0,len(tx),64):
                ledger.check();indices=torch.as_tensor(permutation[begin:begin+64],device='cuda')
                optimizer.zero_grad(set_to_none=True);ledger.add('training_forwards',1,save=False);ledger.add('sequence_exposures',len(indices),save=False)
                prediction=model(x[indices]).flatten();loss=torch.mean((prediction-y[indices])**2)
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite_fixed_epoch_loss')
                ledger.add('new_backward_calls',1,save=False);loss.backward();ledger.add('optimizer_updates',1,save=False);optimizer.step()
                updates+=1;exposures+=len(indices)
        event1.record();torch.cuda.synchronize();model.eval();models.append(model)
        np.savez_compressed(folder/f'member{member}_fixed_schedule.npz',orders=np.stack(orders),batch_size=np.array(64))
        value={'member':member,'initial_seed':seed32(seed,10,member),'inherited_epoch':count,
          'epoch_source':str(epoch_source.relative_to(ROOT)),'validation_MSE':None,
          'fixed_epoch':{'epochs':count,'updates':updates,'training_forwards':updates,'sequence_exposures':exposures,
            'validation_forwards':0,'batch_size':64,'training_rows':len(tx),'last_batch_size':len(tx)%64 or 64,
            'wall_seconds':time.perf_counter()-clock,'CPU_seconds':time.process_time()-phase_cpu,
            'CUDA_event_elapsed_ms':float(event0.elapsed_time(event1))}}
        records.append(value);write(folder/f'member{member}.json',value)
        ledger.add('member_fits_completed');ledger.add('fixed_epoch_member_phases_completed')
    torch.save({'state_dicts':[m.state_dict() for m in models],'scales':[scale]*5,'inherited_epochs':epochs},folder/'fitted_state.pt')
    cost={'started_unix':started_unix,'finished_unix':time.time(),'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,'selection_performed':False,
      'selection_seconds':0.0,'refit_seconds':0.0,'fixed_epoch_seconds':sum(v['fixed_epoch']['wall_seconds'] for v in records),
      'members':5,'member_fit_phases':5,'validation_forwards':0,'pseudo_rows':len(pseudo_y)}
    write(folder/'cost.json',cost);ledger.add('ensemble_fits_completed');ledger.event('fixed_epoch_ensemble_fit',folder,cost)
    return Ensemble(models,[scale]*5),cost
