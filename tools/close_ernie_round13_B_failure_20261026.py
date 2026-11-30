"""Close the stopped batch using saved arrays and logs only; no model imports."""
from pathlib import Path
import csv,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/ernie_round13_B_20261026'
EVIDENCE=ROOT/'evidence/ernie_round13_B_20261026/runs'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    frozen=read(ROOT/'configs/experiments/ernie_round13_B_20261026/frozen_plan.json');ledger=read(REPORT/'call_ledger.json')
    extract=EVIDENCE/'ernie_round13_B_20261026_extract';prep=EVIDENCE/'ernie_round13_B_20261026_prepare';folder=extract/'checkpoints'
    assert (extract/'FAILED').exists() and not (extract/'DONE').exists() and (prep/'DONE').exists()
    assert ledger['attempts']==ledger['completed']=={'encoder_inputs':2004,'contexts':0,'predicts':0,'logical_views':0,'tree_fits':0}
    features=np.load(folder/'PT_features.npy');assert features.shape==(2004,66) and features.dtype==np.float32 and np.isfinite(features).all()
    cells=[read(p) for p in (folder/'cells').glob('PT_*.json')];assert len(cells)==2004
    with (ROOT/'data/latest_20261021/dataset.csv').open(encoding='utf-8-sig',newline='') as f:ids=[row['candidate_id'] for row in csv.DictReader(f)]
    cells.sort(key=lambda x:x['index']);assert [x['candidate_id'] for x in cells]==ids
    pos=[115,116,117,118,119,133,134,135,136,137,138,139]
    for i in [0,1001,2003]:
        with np.load(folder/f'PT_certificate_{i}.npz') as a:
            raw=a['raw'].astype(np.float64);direct=np.asarray([.5*(raw[p,q]+raw[q,p]) for j,p in enumerate(pos) for q in pos[j+1:]],dtype=np.float32)
            assert np.array_equal(direct,features[i])
    assert not (folder/'RND_features.npy').exists()
    events=[json.loads(s) for s in (REPORT/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sum(x['n'] for x in events if x['status']=='ATTEMPTED')==2004 and sum(x['n'] for x in events if x['status']=='COMPLETED')==2004
    assert len(list((REPORT/'splits').glob('*.json')))==60
    partial={'status':'PASS_COMPLETED_PT_PARTIAL_ONLY','formal_flow_accepted':False,'PT_rows':2004,'PT_columns':66,'candidate_alignment':True,'all_finite':True,'direct_readout_certificates':3,'saved_shared_splits':60,'model_calls_added':0,'scope':'completed PT cache and bookkeeping only; no scientific performance evaluation'}
    write(REPORT/'partial_array_audit.json',partial)
    decision={'status':'CLOSED_FAILED_IMPLEMENTATION','scientific_result':'NOT_EVALUATED','failure_stage':'extract: random encoder setup','failure_reason':'torch.set_num_interop_threads(1) called a second time after PT inference in the same process','completed_PT_inputs':2004,'completed_RND_inputs':0,'encoder_setup_attempts':{'PT':1,'RND':1},'failed_encoder_setup_attempts':1,'failed_sequence_forward_attempts':0,'random_initialization_called':False,'completed_development_prediction_cells':0,'planned_development_prediction_cells':480,'actual_call_ledger':ledger,'scientific_gates':{key:None for key in frozen['scientific_gates']},'cost_gate_results':None,'effective_development_gain':None,'pretraining_attribution':'NOT_EVALUATED','confirmation_eligible':False,'confirmation_ineligibility_reason':'incomplete workflow; no development predictions or complete audit','confirmation_started':False,'additional_runs_started':False,'automatic_retry':False,'current_mainline_retained':['fixed TabICL+P12','fixed XGB+P12','original three-member equal rank fusion'],'round12_state':'CLOSED_FAILED_IMPLEMENTATION','closure_unix':time.time(),'batch_elapsed_seconds_at_closure':time.time()-frozen['batch_start_unix'],'repair_proposal_only':'place PyTorch interop thread initialization once at process startup before PT/RND state iteration; preserve failed source and use a separately authorized new source/run; no scientific recipe change needed'}
    decision['scientific_gates']['complete_prediction_and_independent_audit_required']=False
    write(REPORT/'stage_decision.json',decision)
    units=[]
    for phase in ['random','motif']:
        for seed in frozen[phase+'_seeds']:
            for arm in ['T','B','M_B_RND','M_B_PRIOR','B_XGB','B_CAT','B_RF','B_FUSION']:units.append({'phase':phase,'seed':seed,'recipe_id':arm,'status':'NOT_EXECUTED_AFTER_IMPLEMENTATION_STOP'})
    with (REPORT/'unexecuted_development_units.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(units[0]));writer.writeheader();writer.writerows(units)
    costs=read(folder/'PT_costs.json');stage=read(REPORT/'stages/ernie_round13_B_20261026_extract.json')
    write(REPORT/'partial_costs.json',{'PT':{k:v for k,v in costs.items() if k!='per_input'},'failed_encoder_stage':stage,'whole_encoder_process_wall_seconds':ledger['encoder_wall_seconds'],'cold_B_over_T':None,'single_e2e_seconds':None,'query401_e2e_seconds':None,'cost_gate_evaluable':False,'missing_not_zero_filled':True})
    print(json.dumps({'status':decision['status'],'PT_completed':2004,'development_predictions':0,'partial_array_audit':partial['status'],'no_model_calls_added':True}))
if __name__=='__main__':main()
