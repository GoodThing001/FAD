"""Execute the frozen one-shot design once, then park awaiting real labels."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    __package__='scripts.reproduction.one_shot_1000_design_v1_20261030'
from .common import ROOT,OUT,CFG,EVIDENCE,TAG,read,write,table

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--log-dir',required=True);ap.add_argument('--protocol-id',default='PENDING_PROTOCOL');a=ap.parse_args()
    assert a.protocol_id=='PENDING_PROTOCOL'
    resource=read(OUT/'execution_resource_manifest.json');assert read(EVIDENCE/'CPU_RULE_TESTS_PASS.json')['status']=='PASS_CPU_RULES'
    assert not (OUT/'call_ledger.json').exists(),'existing_attempt_cannot_restart'
    log=ROOT/a.log_dir;log.mkdir(parents=True,exist_ok=False)
    limits={'model_loads_attempted':1,'contexts_attempted':1,'predicts_attempted':480,'views_charged':3840}
    ledger={k:0 for k in ['model_loads_attempted','model_loads_completed','contexts_attempted','contexts_completed','predicts_attempted','predicts_returned','predicts_completed','views_charged','views_completed']}
    write(OUT/'call_ledger.json',ledger);write(OUT/'model_process_started.json',{'pid':os.getpid(),'observed_unix':time.time()})
    started=time.time();cpu=time.process_time();model=None;stage='startup'
    def charge(key,n=1):
        now=time.time()
        if now>resource['task_deadline_unix'] or now>resource['model_deadline_unix']:raise TimeoutError('absolute_time_budget')
        if ledger[key]+n>limits.get(key,float('inf')):raise RuntimeError('cumulative_budget_'+key)
        ledger[key]+=n;write(OUT/'call_ledger.json',ledger)
    try:
        from .model import FixedT
        from .rules import choose_anchors,add_anchor_doubles,select
        from .delivery import export,report
        d0=read(OUT/'D0.json');p0=read(OUT/'P0_sources.json');r=read(OUT/'R100_frozen.json')['draw_order'];submitted=read(OUT/'submission_registry_snapshot.json')['excluded_codes']
        model=FixedT(read(CFG/'scorer.json'),resource,charge);model.fit();pred={}
        def score(group,keys):
            pending=sorted(set(keys)-set(pred));blocks=[]
            for i in range(0,len(pending),256):
                folder=OUT/'blocks'/group/f'{i//256:04d}';blocks.append({'folder':folder.relative_to(OUT).as_posix(),'codes':pending[i:i+256]})
            write(OUT/'blocks'/group/'manifest.json',{'pending_codes':pending,'reused_codes':sorted(set(keys)&set(pred)),'blocks':blocks})
            for index,block in enumerate(blocks,1):
                pred.update(model.predict(block['codes'],OUT/block['folder']))
                write(OUT/'progress.json',{'stage':group,'block':index,'group_blocks':len(blocks),'predicted_unique':len(pred),'ledger':ledger,'time_unix':time.time()})
                print(f'{group} {index}/{len(blocks)}; unique={len(pred)}; attempts={ledger["predicts_attempted"]}',flush=True)
            write(OUT/'predictions.json',pred)
        stage='D0';score('D0',d0)
        stage='P0';score('P0',p0)
        anchors,eligible=choose_anchors(d0,pred);write(OUT/'anchors.json',anchors);table(OUT/'anchor_eligibility.csv',eligible)
        extension,excluded=add_anchor_doubles(p0,anchors,d0,submitted);write(OUT/'P_sources.json',p0)
        write(OUT/'pool_counts.json',{'P_unique':len(p0),'extension_unique_new_queries':len(extension),'excluded_extension_occurrences':excluded,'proposal_upper_bound':120354})
        stage='extension';score('extension',extension)
        stage='R';score('R',r)
        model.close();stage='selection';selection=select(d0,p0,r,anchors,pred,submitted);write(OUT/'selection.json',selection)
        export(d0,p0,pred,anchors,selection)
        # Release model objects before CPU-only saved-array recomputation.
        del model;model=None
        import gc
        gc.collect()
        from .audit import main as audit
        stage='CPU_audit';audit()
        write(OUT/'entrypoint_costs.json',{'started_unix':started,'finished_unix':time.time(),'wall_seconds':time.time()-started,'self_CPU_seconds':time.process_time()-cpu,'scope':'entrypoint including inference, selection, export and CPU audit'})
        report()
        state={'status':'awaiting_labels','candidate_package_status':'READY_FOR_REVIEW','batch_id':TAG,'pending':1000,'protocol_id':'PENDING_PROTOCOL','measurement_submissions':0,'new_labels':0,'post_label_model_calls':0}
        write(log/'state.json',state);write(log/'PARKED',state);write(OUT/'READY_FOR_REVIEW.json',state)
        table(ROOT/a.output,[{'status':'awaiting_labels','candidate_count':1000,'n_awaiting':1000,'protocol_id':'PENDING_PROTOCOL','model_loads_attempted':ledger['model_loads_attempted'],'contexts_attempted':ledger['contexts_attempted'],'predicts_attempted':ledger['predicts_attempted'],'views_charged':ledger['views_charged']}])
        print('READY_FOR_REVIEW / PARKED',flush=True);return 3
    except BaseException as exc:
        write(OUT/'FAILED.json',{'status':'STOPPED_NO_AUTOMATIC_RETRY','stage':stage,'error':repr(exc),'traceback':traceback.format_exc(),'ledger':ledger,'time_unix':time.time()})
        print(traceback.format_exc(),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
