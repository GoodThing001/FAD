"""Bounded, label-free ERNIE and fixed TabICL interface measurements."""
from __future__ import annotations
import argparse, copy, csv, json, os, signal, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
CONFIG=ROOT/'configs/experiments/ernie_round13_feasibility_20261026'
REPORT=ROOT/'reports/ernie_round13_feasibility_20261026'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

class Measurement:
    def __init__(self,stage,log):
        self.stage=stage;self.log=log;self.started=time.perf_counter();self.cpu=time.process_time()
        self.data={'stage':stage,'status':'RUNNING','events':[],'attempts':{},'completed':{},'gpu_phase_seconds':None,'peak_host_rss_bytes':None}
        prior=REPORT/'gpu_budget.json'
        self.used=json.loads(prior.read_text())['used_seconds'] if prior.exists() else 0
        allowed=min(900-self.used,1792989969-time.time())
        if allowed<=0:raise RuntimeError('budget_exhausted')
        def timeout(*_):raise TimeoutError('bounded_GPU_or_total_task_time_limit')
        signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,allowed)
        self.save()
    def save(self):
        import resource
        self.data['peak_host_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        write(self.log/'measurement.json',self.data)
    def attempt(self,name):
        self.data['attempts'][name]=self.data['attempts'].get(name,0)+1;self.save()
    def complete(self,name):
        self.data['completed'][name]=self.data['completed'].get(name,0)+1;self.save()
    def timed(self,name,fn,torch=None):
        wall=time.perf_counter();cpu=time.process_time();start=end=None
        if torch is not None:
            torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
        value=fn()
        if torch is not None:end.record();torch.cuda.synchronize()
        self.data['events'].append({'name':name,'wall_seconds':time.perf_counter()-wall,'cpu_seconds':time.process_time()-cpu,'cuda_event_ms':start.elapsed_time(end) if start else None})
        self.save();return value
    def finish(self,status,error=None,torch=None):
        signal.setitimer(signal.ITIMER_REAL,0)
        elapsed=time.perf_counter()-self.started
        self.data.update(status=status,error=error,gpu_phase_seconds=elapsed,cpu_seconds=time.process_time()-self.cpu)
        if torch is not None and torch.cuda.is_initialized():
            self.data['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated();self.data['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
        self.save();write(REPORT/'gpu_budget.json',{'used_seconds':self.used+elapsed,'maximum_seconds':900,'last_stage':self.stage})

def ernie(m):
    import numpy as np
    import torch
    from scripts.reproduction.structure_features_round13_20261026.readouts import ernie_tokens,ernie_input_prior,ernie_attention_pairs,POSITIONS
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    src=ROOT/'external/ernie_round13_feasibility_20261026/ERNIE-RNA'
    sys.path.insert(0,str(src))
    from src.utils import prepare_input_for_ernierna,ErnieRNAOnestage
    from fairseq import checkpoint_utils
    import ernie_rna_utils as attn
    inp=json.loads((CONFIG/'synthetic_inputs.json').read_text())
    assembled=[]
    for row in inp['sequences']:
        ids=ernie_tokens(row['sequence']);one,two=m.timed('official_CPU_input_assembly',lambda:prepare_input_for_ernierna(ids,149))
        local=ernie_input_prior(row['sequence'])
        assert np.array_equal(two[0,:,:,0].numpy().astype(np.float32),local)
        assert np.array_equal(one.numpy()[0],ids) and ids[0]==0 and ids[-1]==2
        assembled.append((one,two.float()))
    m.data['input_contract']={'token_length':151,'positions_1based_equal_token_indices':list(POSITIONS),'official_prior_exact_float32':True,'dtype':'float32','layer':12,'head_zero_based':5}
    original_load=torch.load;captured={}
    def load(*args,**kwargs):
        m.attempt('checkpoint_load')
        if m.data['attempts']['checkpoint_load']>1:raise RuntimeError('checkpoint_load_budget')
        kwargs['weights_only']=False
        result=original_load(*args,**kwargs);captured['state']=result
        return result
    torch.load=load
    try:
        models,args,task=m.timed('checkpoint_load_and_official_build',lambda:checkpoint_utils.load_model_ensemble_and_task([str(ROOT/'external/ernie_round13_feasibility_20261026/ERNIE-RNA_pretrain.pt')],arg_overrides={'data':str(src/'src/dict')},strict=True))
    finally:torch.load=original_load
    pt=models[0];m.complete('checkpoint_load')
    assert (pt.args.encoder_layers,pt.args.encoder_attention_heads,pt.args.encoder_embed_dim)==(12,12,768)
    dictionary=task.dictionary
    assert [dictionary.bos(),dictionary.pad(),dictionary.eos()]==[0,1,2]
    assert [dictionary.index(x) for x in 'GAUC']==[4,5,6,7]
    state=captured['state']['model'];actual=pt.state_dict()
    assert set(state)==set(actual)
    assert all(state[k].shape==actual[k].shape for k in state)
    m.data['checkpoint_contract']={'keys':len(state),'strict_load':True,'matching_keys_and_shapes':True,'args':str(pt.args)}
    write(m.log/'checkpoint_contract.json',m.data['checkpoint_contract'])
    rnd_args=copy.deepcopy(pt.args)
    if getattr(rnd_args,'pretrained_file',None):raise RuntimeError('nested_pretrained_file_not_allowed')
    cls=type(pt)
    del captured,state,actual
    raw_record={};original_attn=attn._scaled_dot_product_attention_2d
    def record_raw(*a,**kw):
        if (a[4] if len(a)>4 else kw.get('dropout_p',0))!=0:raise RuntimeError('active_attention_dropout')
        value=original_attn(*a,**kw);raw_record['last']=value[2];return value
    attn._scaled_dot_product_attention_2d=record_raw
    for label in ['B_PT','B_RND']:
        if label=='B_PT':model=pt
        else:
            m.attempt('random_initialization');torch.manual_seed(2026102632)
            model=m.timed('full_random_initialization',lambda:cls.build_model(rnd_args,task));m.complete('random_initialization')
            m.data['random_state_contract']={'seed':2026102632,'factory':'official_model_class.build_model','load_state_dict_called':False,'all_parameters_new_architecture':True}
        wrapper=m.timed(label+'_device_setup',lambda:ErnieRNAOnestage(model.encoder).float().eval().requires_grad_(False).to('cuda:0'),torch)
        assert all(not x.training for x in wrapper.modules())
        assert all(p.dtype==torch.float32 for p in wrapper.parameters())
        results=[]
        for index,source in enumerate(inp['input_order']):
            one,two=m.timed(label+'_input_assembly',lambda:tuple(x.to('cuda:0') for x in assembled[source]),torch)
            m.attempt(label+'_forward')
            with torch.inference_mode():
                matrix=m.timed(label+'_forward',lambda:wrapper(one,two,return_attn_map=True,i=12,j=5),torch)
            m.complete(label+'_forward')
            def read():
                raw=matrix.detach().cpu().numpy()
                assert raw.shape==(151,151) and np.isfinite(raw).all()
                direct=raw_record['last'].reshape(1,12,151,151)[0,5].detach().cpu().numpy()
                assert np.array_equal(raw,direct)
                values=ernie_attention_pairs(raw)
                manual=np.asarray([(raw[a,b]+raw[b,a])/2 for n,a in enumerate(POSITIONS) for b in POSITIONS[n+1:]],dtype=np.float32)
                assert np.array_equal(values,manual) and np.isfinite(values).all()
                np.savez(m.log/f'{label}_{index}.npz',matrix=raw,features=values)
                if index>=4:
                    reference=results[0 if index==4 else 3]
                    assert np.allclose(values,reference,atol=1e-5,rtol=1e-5)
                return values
            values=m.timed(label+'_readout',read)
            results.append(values)
            write(m.log/f'{label}_{index}.json',{'input_index':source,'complete':True,'raw_pre_softmax_exact':True,'direct_readout_exact':True,'repeat_check':index>=4,'finite':True})
        m.data[label+'_checks']='COMPLETE'
        del wrapper,model,one,two,matrix
        raw_record.clear()
        if label=='B_PT':del pt,models
        import gc;gc.collect();torch.cuda.empty_cache()
    attn._scaled_dot_product_attention_2d=original_attn
    return torch

def tabicl(m):
    import numpy as np
    from scripts.reproduction.tabicl_round10_20261025.model import Runtime,Recorder,fitted_state
    runtime=m.timed('fixed_runtime_setup',Runtime);torch=runtime.torch
    torch.set_num_interop_threads(1)
    rng=np.random.default_rng(2026102633)
    codes=rng.integers(0,4,size=(2004,12))
    p12=np.eye(4,dtype=np.float32)[codes].reshape(2004,48)
    extra=rng.normal(size=(2004,66)).astype(np.float32)
    y=(0.4*p12[:,0]-0.7*p12[:,7]+rng.normal(size=2004)).astype(np.float32)
    np.savez(m.log/'synthetic_matrices.npz',p12=p12,extra=extra,y=y)
    m.data['synthetic_generator']={'seed':2026102633,'p12':'12 uniform nominal 4-state sites, one-hot ACGU','extra':'66 independent standard normal columns','y':'0.4*p12[:,0]-0.7*p12[:,7]+standard normal','training_rows':'0:1603','queries':'1603:2004','real_labels_used':False}
    for width in [48,114]:
        x=p12 if width==48 else np.concatenate([p12,extra],axis=1)
        train,query=x[:1603],x[1603:]
        model=runtime.estimator(2026102633)
        m.attempt('context_'+str(width))
        with torch.inference_mode():m.timed('context_'+str(width),lambda:model.fit(train,y[:1603]),torch)
        m.complete('context_'+str(width))
        state=fitted_state(model,2026102633,np.arange(1603),np.arange(1603,2004))
        means={k:v.standard_scaler_.mean_.copy() for k,v in state['preprocessors'].items()}
        scales={k:v.standard_scaler_.scale_.copy() for k,v in state['preprocessors'].items()}
        target_mean=model.y_scaler_.mean_.copy();target_scale=model.y_scaler_.scale_.copy()
        stats={**{k+'_mean':v for k,v in means.items()},**{k+'_scale':v for k,v in scales.items()},'target_mean':target_mean,'target_scale':target_scale}
        np.savez(m.log/f'train_stats_{width}_before.npz',**stats)
        import joblib
        joblib.dump(state,m.log/f'fitted_state_{width}.joblib')
        recorder=Recorder(model);first=None
        for index,data in enumerate([query,query,query+np.float32(.125)]):
            m.attempt('predict_'+str(width));m.data['attempted_logical_views']=m.data.get('attempted_logical_views',0)+8;m.save()
            with torch.inference_mode():
                output,views=m.timed('predict_'+str(width),lambda:recorder.predict(data,True),torch)
            m.complete('predict_'+str(width))
            assert np.allclose(output,views['raw'].mean(0),atol=1e-6,rtol=1e-6)
            if index==1:assert np.allclose(output,first,atol=1e-5,rtol=1e-5)
            if index==0:first=output.copy()
            assert np.array_equal(model.y_scaler_.mean_,target_mean) and np.array_equal(model.y_scaler_.scale_,target_scale)
            for k,v in model.ensemble_generator_.preprocessors_.items():
                assert np.array_equal(v.standard_scaler_.mean_,means[k]) and np.array_equal(v.standard_scaler_.scale_,scales[k])
            np.savez(m.log/f'train_stats_{width}_after_{index}.npz',**{**{k+'_mean':v.standard_scaler_.mean_ for k,v in model.ensemble_generator_.preprocessors_.items()},**{k+'_scale':v.standard_scaler_.scale_ for k,v in model.ensemble_generator_.preprocessors_.items()},'target_mean':model.y_scaler_.mean_,'target_scale':model.y_scaler_.scale_})
            np.savez(m.log/f'predict_{width}_{index}.npz',output=output,**views)
        assert recorder.logical_views==24
        m.data['completed_logical_views']=m.data.get('completed_logical_views',0)+recorder.logical_views
        m.data['width_'+str(width)]={'views':recorder.logical_views,'finite':True,'inverse_and_mean':True,'query_does_not_change_train_statistics':True}
        recorder.close();del recorder,model,state
        import gc;gc.collect();torch.cuda.empty_cache()
    return torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['ernie','tabicl'],required=True);p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    m=Measurement(a.stage,ROOT/a.log_dir);torch=None
    try:
        torch=(ernie if a.stage=='ernie' else tabicl)(m)
        m.finish('COMPLETE_TECHNICAL_CHECKS',torch=torch)
        with (ROOT/a.output).open('w') as f:
            w=csv.writer(f);w.writerow(['stage','status']);w.writerow([a.stage,'COMPLETE_TECHNICAL_CHECKS'])
    except BaseException:
        m.finish('FAILED_TECHNICAL_CHECK',traceback.format_exc(),sys.modules.get('torch'))
        raise

if __name__=='__main__':main()
