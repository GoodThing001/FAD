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
        start=time.perf_counter();cpu=time.process_time();t=torch.as_tensor(x,device='cuda',dtype=torch.float32);values=[]
        ledger.add('ensemble_predictions_attempted')
        with torch.inference_mode():
            for model,(mean,std) in zip(self.models,self.scales):
                ledger.add('member_predictions_attempted');model.eval()
                values.append(model(t).flatten().cpu().numpy().astype(float)*std+mean)
        torch.cuda.synchronize();out=np.asarray(values);assert out.shape==(5,len(x)) and np.isfinite(out).all()
        cost={'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,'member_forwards':5}
        folder.mkdir(parents=True,exist_ok=False);np.savez_compressed(folder/'predictions.npz',members=out)
        write(folder/'cost.json',cost);ledger.add('ensemble_predictions_completed');return out,cost

def fit(real_x,real_y,real_indices,pseudo_x,pseudo_y,seed,folder,ledger):
    start=time.perf_counter();cpu=time.process_time();folder.mkdir(parents=True,exist_ok=False)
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
            ledger.add('member_fits_attempted');clock=time.perf_counter();phase_cpu=time.process_time()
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
                ledger.check();model.train();permutation=rng.permutation(len(tx))
                for begin in range(0,len(tx),64):
                    ledger.check();indices=torch.as_tensor(permutation[begin:begin+64],device='cuda')
                    optimizer.zero_grad(set_to_none=True);prediction=model(x[indices]).flatten()
                    loss=torch.mean((prediction-y[indices])**2)
                    if not torch.isfinite(loss):raise FloatingPointError('nonfinite_training_loss')
                    loss.backward();optimizer.step();updates+=1;exposures+=len(indices)
                if phase=='selection':
                    model.eval()
                    with torch.inference_mode():value=float(torch.mean((model(vx).flatten()*sig+mu-vy)**2).item())
                    assert np.isfinite(value);record['validation_MSE'].append(value)
                    if value<best:best=value;chosen=epoch;stale=0
                    else:stale+=1
                    if stale>=10:break
            torch.cuda.synchronize()
            record[phase]={'epochs':epoch,'updates':updates,'sequence_exposures':exposures,
              'training_forwards':updates,'validation_forwards':epoch if phase=='selection' else 0,
              'wall_seconds':time.perf_counter()-clock,'CPU_seconds':time.process_time()-phase_cpu}
            ledger.counts['optimizer_updates']=ledger.counts.get('optimizer_updates',0)+updates
            ledger.counts['training_forwards']=ledger.counts.get('training_forwards',0)+updates
            ledger.counts['sequence_exposures']=ledger.counts.get('sequence_exposures',0)+exposures
            ledger.counts['validation_forwards']=ledger.counts.get('validation_forwards',0)+(epoch if phase=='selection' else 0)
            ledger.add('member_fits_completed')
            if phase=='selection':
                record['selected_epoch']=chosen;del optimizer,model
        model.eval();models.append(model);scales.append(final_scale);records.append(record)
        write(folder/f'member{member}.json',record)
    torch.save({'state_dicts':[m.state_dict() for m in models],'scales':scales,'selected_epochs':[r['selected_epoch'] for r in records]},folder/'fitted_state.pt')
    cost={'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,
      'selection_seconds':sum(r['selection']['wall_seconds'] for r in records),
      'refit_seconds':sum(r['refit']['wall_seconds'] for r in records),'members':5,'member_fit_phases':10,
      'pseudo_rows':len(pseudo_y)}
    write(folder/'cost.json',cost);ledger.add('ensemble_fits_completed');return Ensemble(models,scales),cost
