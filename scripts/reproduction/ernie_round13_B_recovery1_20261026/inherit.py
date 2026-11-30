"""Verify completed source units and inherit the original cumulative budget."""
from pathlib import Path
import ast,csv,hashlib,json,shutil,time
ROOT=Path(__file__).resolve().parents[3]
OLD='ernie_round13_B_20261026';NEW='ernie_round13_B_recovery1_20261026'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    import numpy as np
    old=ROOT/'reports'/OLD;new=ROOT/'reports'/NEW;new.mkdir(exist_ok=True)
    assert not (new/'call_ledger.json').exists()
    frozen=read(ROOT/'configs/experiments'/NEW/'frozen_plan.json');original=read(ROOT/'configs/experiments'/OLD/'frozen_plan.json')
    assert {k:v for k,v in frozen.items() if k!='continuation'}==original
    assert time.time()<frozen['batch_deadline_unix']
    ledger=read(old/'call_ledger.json')
    assert ledger['attempts']==ledger['completed']==dict(encoder_inputs=2004,contexts=0,predicts=0,logical_views=0,tree_fits=0)
    assert ledger['encoder_wall_seconds']==ledger['model_wall_seconds']==53.57919795601629
    active=read(ROOT/'data/active_dataset.json');assert active['dataset_id']=='fad_latest_20261021'
    assert hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest()==frozen['dataset']['sha256'].lower()
    folder=ROOT/'runs'/(OLD+'_extract')/'checkpoints';prepare=ROOT/'runs'/(OLD+'_prepare')
    assert (prepare/'DONE').exists() and (folder.parent/'FAILED').exists()
    with (ROOT/active['path']).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    values=np.load(folder/'PT_features.npy');assert values.shape==(2004,66) and np.isfinite(values).all()
    costs=read(folder/'PT_costs.json');assert [x['candidate_id'] for x in costs['per_input']]==[x['candidate_id'] for x in rows]
    for i in range(2004):
        cell=read(folder/'cells'/f'PT_{i}.json');assert cell['status']=='COMPLETE' and cell['index']==i and cell['candidate_id']==rows[i]['candidate_id']
    positions=[115,116,117,118,119,133,134,135,136,137,138,139]
    for i in [0,1001,2003]:
        with np.load(folder/f'PT_certificate_{i}.npz') as c:
            m=c['raw'].astype(np.float64);direct=np.array([.5*(m[p,q]+m[q,p]) for j,p in enumerate(positions) for q in positions[j+1:]],np.float32)
            assert np.array_equal(direct,values[i])
    for phase in ['random','motif']:
        for seed in frozen[phase+'_seeds']:
            d=read(old/'splits'/f'{seed}.json');tr=d['train'];te=d['test']
            assert d['phase']==phase and set(tr).isdisjoint(te) and sorted(tr+te)==list(range(2004))
            if phase=='random':assert (len(tr),len(te))==(1603,401)
            else:assert {rows[i]['Sequence'][114:119] for i in tr}.isdisjoint({rows[i]['Sequence'][114:119] for i in te})
    tree=ast.parse((Path(__file__).parent/'encoder.py').read_text(encoding='utf-8'))
    calls={n.name:sum(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='set_num_interop_threads' for x in ast.walk(n)) for n in tree.body if isinstance(n,ast.FunctionDef)}
    assert calls['main']==1 and calls['setup']==0
    shutil.copytree(old/'splits',new/'splits')
    for name in ['call_ledger.json','attempts.jsonl']:shutil.copy2(old/name,new/name)
    shutil.copy2(old/'process_costs/extract.json',new/'inherited_extract_process_cost.json')
    result={'status':'PASS_REUSE_AND_MINIMAL_REPAIR_CHECKS','source_batch':OLD,'PT_rows_verified':2004,'saved_readout_certificates':3,'shared_splits_reused':60,'original_prepare_run':str(prepare.relative_to(ROOT)),'inherited_ledger':ledger,'original_deadline_unix':frozen['batch_deadline_unix'],'thread_initialization_once_per_process':True,'model_calls_added':0,'failed_encoder_setup_attempts_carried_forward':1,'old_failure_preserved':True,'verified_unix':time.time()}
    (new/'continuation_acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
if __name__=='__main__':main()
