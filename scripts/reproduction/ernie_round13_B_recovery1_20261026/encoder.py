"""Frozen official ERNIE extraction, query deployment and independent re-extraction."""
from pathlib import Path
import argparse,gc,pickle,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import Budget,REPORT,plan,write,read,out,stage_clock,timed,memory

def setup(state,architecture):
    import torch
    p=plan()['encoder'];src=ROOT/p['source_dir'];sys.path.insert(0,str(src))
    from src.utils import ErnieRNAOnestage,prepare_input_for_ernierna
    from fairseq import checkpoint_utils
    if state=='PT':
        original=torch.load
        def load(*a,**kw):kw['weights_only']=False;return original(*a,**kw)
        torch.load=load
        try:(models,_,task),cost=timed(lambda:checkpoint_utils.load_model_ensemble_and_task([str(ROOT/p['weight'])],arg_overrides={'data':str(src/'src/dict')},strict=True))
        finally:torch.load=original
        model=models[0]
        if architecture is not None:
            with Path(architecture).open('wb') as f:pickle.dump(model.args,f,protocol=5)
        initialization='official_generic_strict_checkpoint_load'
    else:
        from src.ernie_rna.tasks.ernie_rna import RNATwoDMaskedLMTask
        from src.ernie_rna.models.ernie_rna import RNATwoDModel
        with (out('extract')/'architecture.pkl').open('rb') as f:args=pickle.load(f)
        assert args.pretrained_file is None
        task=RNATwoDMaskedLMTask.setup_task(args)
        torch.manual_seed(2026102632)
        model,cost=timed(lambda:RNATwoDModel.build_model(args,task))
        initialization='official_full_random_factory_seed_2026102632'
    wrapper,device=timed(lambda:ErnieRNAOnestage(model.encoder).float().eval().requires_grad_(False).to('cuda:0'),torch)
    del model
    if state=='PT':del models
    return wrapper,prepare_input_for_ernierna,torch,{'initialization':initialization,'load_or_initialization':cost,'device_setup':device}

def encode(sequences,ids,state,output,budget,unit,certificates=False):
    physical=time.perf_counter()
    import numpy as np
    from scripts.reproduction.structure_features_round13_20261026.readouts import ernie_tokens,ernie_attention_pairs
    output.mkdir(parents=True,exist_ok=True)
    wrapper,prepare,torch,resource=setup(state,output/'architecture.pkl' if unit=='extract_PT' else None)
    features=np.lib.format.open_memmap(output/(state+'_features.npy'),mode='w+',dtype=np.float32,shape=(len(sequences),66))
    costs=[];begin=time.perf_counter()
    for i,seq in enumerate(sequences):
        clock=time.perf_counter();cpu=time.process_time()
        one,two=prepare(ernie_tokens(seq),149)
        one,two=one.to('cuda:0'),two.float().to('cuda:0')
        budget.reserve('encoder_inputs',unit+'_'+str(i))
        with torch.inference_mode():matrix,forward=timed(lambda:wrapper(one,two,return_attn_map=True,i=12,j=5),torch)
        budget.complete('encoder_inputs',unit+'_'+str(i))
        raw=matrix.detach().cpu().numpy();features[i]=ernie_attention_pairs(raw)
        if not np.isfinite(features[i]).all():raise ValueError('nonfinite_ERNIE_features')
        if certificates or i in plan()['feature_audit_indices']:
            np.savez(output/(state+f'_certificate_{i}.npz'),raw=raw,features=features[i].copy())
        costs.append({'index':i,'candidate_id':str(ids[i]),'wall_seconds':time.perf_counter()-clock,'cpu_seconds':time.process_time()-cpu,'forward_wall_seconds':forward['wall_seconds'],'cuda_ms':forward['cuda_ms']})
        write(output/'cells'/(state+f'_{i}.json'),{'status':'COMPLETE',**costs[-1]})
        features.flush()
        if i%50==0 or i+1==len(sequences):write(output/(state+'_progress.json'),{'complete':i+1,'total':len(sequences),'last_candidate_id':str(ids[i])})
    del features
    resource.update(sequence_count=len(sequences),loop_wall_seconds=time.perf_counter()-begin,physical_state_seconds=time.perf_counter()-physical,per_input=costs,**memory(torch))
    write(output/(state+'_costs.json'),resource)
    del wrapper,one,two,matrix;gc.collect();torch.cuda.empty_cache()
    return resource

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['full','query','audit'],required=True);p.add_argument('--state',choices=['PT','RND']);p.add_argument('--query');p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    stage=Path(a.log_dir).parts[-2];folder=ROOT/a.log_dir;folder.mkdir(parents=True,exist_ok=True)
    with stage_clock(stage,encoder=True,model=True) as started:
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        import numpy as np,pandas as pd
        from scripts.reproduction.structure_features_round13_20261026.readouts import ernie_raw_prior_pairs
        budget=Budget()
        if a.mode=='full':
            import shutil
            inherited=ROOT/'runs/ernie_round13_B_20261026_extract/checkpoints'
            for name in ['PT_features.npy','PT_costs.json','PT_progress.json','architecture.pkl','common_setup.json','PT_certificate_0.npz','PT_certificate_1001.npz','PT_certificate_2003.npz']:
                shutil.copy2(inherited/name,folder/name)
            shutil.copytree(inherited/'cells',folder/'cells')
            frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['candidate_id','Sequence'])
            write(folder/'continuation_setup.json',{'wall_seconds':time.perf_counter()-started,'labels_accessed':False})
            for state in ['RND']:encode(frame.Sequence.tolist(),frame.candidate_id.tolist(),state,folder,budget,'extract_'+state)
            prior=np.stack([ernie_raw_prior_pairs(s) for s in frame.Sequence]);np.save(folder/'PRIOR_features.npy',prior)
            write(folder/'candidate_order.json',{'candidate_id':frame.candidate_id.tolist(),'sequence':frame.Sequence.tolist(),'gbsa_accessed':False})
            count=2004
        elif a.mode=='query':
            q=read(ROOT/a.query);encode(q['sequences'],q['candidate_id'],a.state,folder,budget,stage)
            count=len(q['sequences'])
        else:
            frame=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['candidate_id','Sequence']);ix=plan()['feature_audit_indices']
            for state in ['PT','RND']:
                encode(frame.Sequence.iloc[ix].tolist(),frame.candidate_id.iloc[ix].tolist(),state,folder,budget,'audit_'+state,True)
                actual=np.load(folder/(state+'_features.npy'));expected=np.load(out('extract')/(state+'_features.npy'))[ix]
                assert np.allclose(actual,expected,atol=1e-5,rtol=1e-5),'independent_feature_reextract'
            count=6
        pd.DataFrame([{'status':'COMPLETE','inputs':count}]).to_csv(ROOT/a.output,index=False)
if __name__=='__main__':main()
