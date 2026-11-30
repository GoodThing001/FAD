"""Registered stage entry point with finite cumulative accounting."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    __package__='scripts.reproduction.one_shot_1000_predict_gain_v2_20261031'
from .common import ROOT,TAG,CFG,OUT,read,write,table,Ledger

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['development','confirmation','candidates'],required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    assert (OUT/'remote_CPU_RULE_TESTS_PASS.json').exists(),'CPU_rules_must_pass'
    assert not (OUT/(args.stage+'_started.json')).exists(),'stage_already_attempted_no_automatic_retry'
    start=time.time();cpu=time.process_time();write(OUT/(args.stage+'_started.json'),{'pid':os.getpid(),'started_unix':start})
    ledger=Ledger();runtime=None
    try:
        from .model import Runtime
        runtime=Runtime(ledger,args.stage)
        if args.stage=='candidates':
            from .delivery import execute
            execute(runtime);return_code=3
        else:
            from .replay import execute
            records,decision=execute(args.stage,runtime);return_code=0
        runtime.close()
        from .independent_audit import audit_replay,audit_candidates
        if args.stage=='candidates':audit_candidates()
        else:audit_replay(args.stage)
        runid=TAG if args.stage=='candidates' else TAG+'_'+args.stage
        state={'status':'awaiting_labels' if return_code==3 else 'offline_replay_complete','stage':args.stage,'new_real_labels':0,
               'measurement_submissions':0,'R_revealed':False,'protocol_id':'PENDING_PROTOCOL'}
        if return_code==3:
            checkpoint=ROOT/'runs'/runid/'checkpoints';checkpoint.mkdir(exist_ok=False)
            write(checkpoint/'state.json',state);write(checkpoint/'PARKED',state)
        else:write(ROOT/'runs'/runid/'offline_completion.json',state)
        table(ROOT/'runs'/runid/'metrics.csv',[{'stage':args.stage,'status':state['status'],'model_calls_total':ledger.values['predicts_attempted']}])
        write(OUT/(args.stage+'_process_costs.json'),{'wall_seconds':time.time()-start,'self_CPU_seconds':time.process_time()-cpu,'scope':'stage entry process including inference, selection and output','ledger':ledger.values})
        if return_code==3:write(OUT/'READY_FOR_REVIEW.json',dict(state,status='READY_FOR_REVIEW',run_marker='PARKED',candidate_count=1000,R_count=100,adopted_method=read(OUT/'confirmation_decision.json')['adopted_method']))
        return return_code
    except BaseException as exc:
        write(OUT/(args.stage+'_FAILED.json'),{'status':'STOPPED_NO_AUTOMATIC_RETRY','error':repr(exc),'traceback':traceback.format_exc(),
              'ledger':ledger.values,'time_unix':time.time(),'wall_seconds':time.time()-start,'self_CPU_seconds':time.process_time()-cpu})
        print(traceback.format_exc(),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
