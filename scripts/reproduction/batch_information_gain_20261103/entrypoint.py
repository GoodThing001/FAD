"""Bounded paired predictive replay using one native TabICL weight image."""
import argparse
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import signal
import sys
import time
import traceback
import numpy as np
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]));__package__='scripts.reproduction.batch_information_gain_20261103'
from .common import ROOT,CFG,OUT,TAG,read,write,table,data,code_array,Ledger,validate_split
from .acquisition import represent,choose
from .statistics import metrics,development,confirmation


def cell(runtime,spec,methods,frame,keys,y,records):
    runtime.ledger.tick();validate_split(spec)
    start,cpu=time.time(),time.process_time()
    folder=OUT/spec['stage']/spec['phase']/str(spec['seed']);folder.mkdir(parents=True,exist_ok=False)
    write(folder/'split.json',spec)
    L,U,H=[np.array(spec[k],dtype=int) for k in ['L','U','H']]
    ids=np.array([r['candidate_id'] for r in frame])
    model=runtime.fit(code_array(keys[L]),y[L],ids[L],spec['model_seed'],folder/'initial_context')
    query=np.array(sorted(list(L)+list(U),key=lambda i:int(keys[i])),dtype=int)
    p=model.predict(code_array(keys[query]),ids[query],'acquisition')
    lookup=dict(zip(map(int,query),map(float,p)))
    pl,pu=np.array([lookup[int(i)] for i in L]),np.array([lookup[int(i)] for i in U])
    fl,fu,fr,cov=represent(code_array(keys[L]),code_array(keys[U]),code_array(keys[U]),pl,pu,pu,y[L],spec['seed'],folder/'geometry')
    selected,selection={},{}
    for method in methods:
        begin,pcpu=time.time(),time.process_time()
        chosen,trace=choose(method,fl,fu,fr,cov,900,spec['seed'],pu,runtime.ledger.tick)
        assert len(chosen)==len(set(chosen))==900
        selected[method]=U[chosen].tolist()
        selection[method]={'indices_in_U':chosen,'trace':trace,'CPU_seconds':time.process_time()-pcpu,'wall_seconds':time.time()-begin}
    write(folder/'selection.json',selection)
    write(folder/'committed_batches.json',{'committed_unix':time.time(),'methods':selected,
          'candidate_ids':{m:ids[v].tolist() for m,v in selected.items()},'U_labels_used':False,'H_labels_used':False})
    write(folder/'oracle_reveal.json',{'reveal_unix':time.time(),'selected_labels':{m:y[v] for m,v in selected.items()},'role':'historical labels after all method commitments'})
    baseline=model.predict(code_array(keys[H]),ids[H],'H_evaluation')
    base=metrics(y[H],baseline)
    np.savez_compressed(folder/'initial_evaluation.npz',indices=H,truth=y[H],prediction=baseline)
    records.append({'stage':spec['stage'],'phase':spec['phase'],'seed':spec['seed'],'method':'initial',**base,'learning_increment':0.})
    del model
    for method in methods:
        train=sorted(spec['L']+selected[method],key=lambda i:frame[i]['candidate_id'])
        fitted=runtime.fit(code_array(keys[train]),y[train],ids[train],spec['model_seed'],folder/method/'context')
        prediction=fitted.predict(code_array(keys[H]),ids[H],'H_evaluation');score=metrics(y[H],prediction)
        np.savez_compressed(folder/method/'evaluation.npz',indices=H,truth=y[H],prediction=prediction,train_indices=train,selected_indices=selected[method])
        record={'stage':spec['stage'],'phase':spec['phase'],'seed':spec['seed'],'method':method,**score,'learning_increment':score['spearman']-base['spearman']}
        records.append(record);write(folder/method/'record.json',record);del fitted
    write(folder/'COMPLETE.json',{'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start,'methods':methods,'labels_each':900})


def replay(output):
    from .model import Runtime
    from .independent_audit import audit
    plan=read(CFG/'frozen_plan.json');assert read(OUT/'CPU_RULE_TESTS_PASS.json')['success']
    assert not (OUT/'started.json').exists(),'NO_AUTOMATIC_RETRY'
    started,cpu=time.time(),time.process_time();write(OUT/'started.json',{'started_unix':started,'pid':os.getpid()})
    ledger=Ledger();records=[]
    def timeout(signum,frame):raise TimeoutError('FROZEN_EXECUTION_DEADLINE')
    if sys.platform!='win32':
        signal.signal(signal.SIGALRM,timeout);signal.signal(signal.SIGTERM,timeout)
        signal.alarm(max(1,int(min(plan['model_process_wall_seconds'],plan['created_unix']+64800-time.time()))))
    try:
        runtime=Runtime(ledger,'replay');frame,keys,y,digest=data();splits=read(CFG/'shared_splits.json')
        completed=0;winner=None
        for stage in ['development','confirmation']:
            if stage=='confirmation' and winner is None:break
            methods=['v2_R','IVR','LCMD','greedy'] if stage=='development' else ['v2_R',winner,'greedy']
            for spec in [s for s in splits if s['stage']==stage]:
                cell(runtime,spec,methods,frame,keys,y,records);completed+=1
                table(OUT/'metrics.csv',records)
                write(OUT/'progress.json',{'cells_complete':completed,'cells_max':260,'stage':stage,'phase':spec['phase'],'seed':spec['seed'],'ledger':ledger.values,'time_unix':time.time()})
                print(f'{completed}/260 {stage} {spec["phase"]} {spec["seed"]}',flush=True)
            if stage=='development':
                dev=development(records);write(OUT/'development_decision.json',dev);winner=dev['winner']
            else:write(OUT/'confirmation_decision.json',confirmation(records,winner))
        decision=read(OUT/'confirmation_decision.json') if winner else {'promote':False,'winner':None,'recommendation':'preserve_v2','reason':'no_development_candidate_passed'}
        write(OUT/'decision.json',decision)
        write(OUT/'replay_independent_audit.json',audit())
        if decision['promote']:
            from .generation import generate
            generate(runtime,decision)
            from .independent_audit import audit_generation
            write(OUT/'candidate_independent_audit.json',audit_generation())
        runtime.close()
        write(OUT/'process_costs.json',{'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-started,
              'ledger':ledger.values,'scope':'model process includes selection and independent audits','monetary_cost':None})
        table(output,[{'status':'COMPLETE_AUDITED_PREDICTIVE_COMPARISON','cells':completed,'promote':decision['promote'],'measurement_submissions':0}])
        return 0
    except BaseException as exc:
        write(OUT/'FAILED.json',{'error':repr(exc),'traceback':traceback.format_exc(),'ledger':ledger.values,
              'wall_seconds':time.time()-started,'CPU_seconds':time.process_time()-cpu,'automatic_retry':False})
        raise
    finally:
        if sys.platform!='win32':signal.alarm(0)


def finalize(output):
    assert read(OUT/'decision.json')['promote'] and read(OUT/'candidate_independent_audit.json')['status']=='PASS'
    checkpoint=output.parent/'checkpoints';checkpoint.mkdir()
    write(checkpoint/'state.json',{'status':'awaiting_labels','batch_id':TAG,'protocol_id':'PENDING_PROTOCOL'})
    write(checkpoint/'PARKED',{'status':'PARKED','batch_directory':str(OUT/'main'),'candidate_count':1000,'training_count':900,'R100':100})
    table(output,[{'status':'PARKED','candidates':1000,'measurement_submissions':0,'real_labels_received':0}])
    return 3


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['cpu-tests','replay','finalize'],required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.stage=='cpu-tests':
        from .cpu_tests import execute
        return execute(args.output)
    return replay(args.output) if args.stage=='replay' else finalize(args.output)


if __name__=='__main__':raise SystemExit(main())
