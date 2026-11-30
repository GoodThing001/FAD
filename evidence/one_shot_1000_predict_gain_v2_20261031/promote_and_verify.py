"""Expose recovered artifacts and verify candidate identity against canonical records."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TAG='one_shot_1000_predict_gain_v2_20261031';V1='one_shot_1000_design_v1_20261030'
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'recovered'
OUT=ROOT/'reports'/TAG

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def copy_new(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert target.read_bytes()==source.read_bytes(),str(target)
    else:shutil.copyfile(source,target)

def main():
    start=time.time();cpu=time.process_time();recovered=SOURCE/'reports'/TAG
    junction_processes=0
    assert (recovered/'complete_process_tree_costs.json').exists()
    frozen_source=read(recovered/'prelaunch_source_manifest_revision_0001.json')
    for relative,expected in frozen_source.items():
        saved=(SOURCE/relative).read_bytes()
        assert hashlib.sha256(saved).hexdigest()==expected,relative
        assert saved==(ROOT/relative).read_bytes(),relative
    for file in recovered.iterdir():
        if file.is_file():copy_new(file,OUT/file.name)
    for folder in ['main','family_control_NOT_FOR_MEASUREMENT']:
        for file in (recovered/folder).rglob('*'):
            if file.is_file():copy_new(file,OUT/file.relative_to(recovered))
    for name in ['development','confirmation','generation']:
        target=OUT/name;source=recovered/name
        assert source.is_dir()
        if not target.exists():
            command="New-Item -ItemType Junction -Path '"+str(target).replace("'","''")+"' -Target '"+str(source).replace("'","''")+"' | Out-Null"
            subprocess.run(['powershell','-NoProfile','-Command',command],check=True)
            junction_processes+=1
        assert target.resolve()==source.resolve()
    for run_id in [TAG,TAG+'_development',TAG+'_confirmation']:
        for file in (SOURCE/'runs'/run_id).rglob('*'):
            if file.is_file():copy_new(file,ROOT/'runs'/run_id/file.relative_to(SOURCE/'runs'/run_id))
    for file in (HERE/'v1_preservation_baseline').iterdir():assert file.read_bytes()==(ROOT/'reports'/V1/file.name).read_bytes(),file.name
    admission=read(HERE/'v1_admission.json');cp=ROOT/'runs'/V1/'checkpoints'
    assert read(cp/'protocol_binding.json')==admission['binding'] and read(cp/'state.json')==admission['state']
    assert read(cp/'label_returns_v1/state.json')['received_total']==0
    active=read(ROOT/'data/active_dataset.json');assert hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()==active['sha256'].upper()
    canonical=sorted(rows(ROOT/active['path']),key=lambda r:r['candidate_id']);cache=np.load(OUT/'D0_inputs.npz')
    np.testing.assert_array_equal(cache['candidate_id'],[r['candidate_id'] for r in canonical])
    np.testing.assert_array_equal(cache['y'],[float(r['gbsa']) for r in canonical])
    positions=(115,116,117,118,119,133,134,135,136,137,138,139)
    canonical_codes=[''.join(r['Sequence'][p-1] for p in positions) for r in canonical]
    np.testing.assert_array_equal(cache['codes'],canonical_codes)
    reference=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
    original=rows(ROOT/'reports'/V1/'candidates_1000.csv');rmap={r['candidate_id']:r['sequence'] for r in original if r['R_external_holdout']=='True'}
    original_draw=read(ROOT/'reports'/V1/'R100_frozen.json')['draw_order']
    for name in ['main','family_control_NOT_FOR_MEASUREMENT']:
        records=rows(OUT/name/'candidates_1000.csv');assert len(records)==len({r['Sequence'] for r in records})==1000
        assert list(records[0])[:5]==['candidate_id','Sequence','gbsa','dock','length']
        assert not {r['Sequence'] for r in records}&{r['Sequence'] for r in canonical}
        for row in records:
            seq=row['Sequence'];assert len(seq)==149 and set(seq)<=set('ACGU') and row['length']=='149'
            assert all(seq[i]==reference[i] for i in range(149) if i+1 not in positions)
            key=''.join(seq[p-1] for p in positions);assert row['code']==key and row['A']==key[:5] and row['B']==key[5:]
            assert row['gbsa']==row['dock']=='' and row['protocol_id']=='PENDING_PROTOCOL' and row['measurement_status']=='pending'
            if row['R_external_holdout']=='True':assert rmap[row['candidate_id']]==seq
            else:
                number=int(key.translate(str.maketrans('ACGU','0123')),4);assert row['candidate_id']==f'PGV2_{number:08d}' and row['candidate_id'] not in rmap
        assert [r['code'] for r in records if r['R_external_holdout']=='True']==original_draw
        assert len([r for r in records if r['R_external_holdout']=='True'])==100
        template=rows(OUT/name/'labels_return_template.csv');assert len(template)==1000
        for a,b in zip(records,template):assert a['candidate_id']==b['candidate_id'] and a['Sequence']==b['sequence'] and b['gbsa']=='' and b['measurement_status']=='pending'
        order=rows(OUT/name/'measurement_order.csv');assert {r['candidate_id'] for r in order}=={r['candidate_id'] for r in records} and len(order)==1000
    for stage in ['development','confirmation']:
        run=ROOT/'runs'/(TAG+'_'+stage);assert (run/'DONE').exists() and not (run/'FAILED').exists()
    run=ROOT/'runs'/TAG;assert (run/'PARKED').exists() and not (run/'DONE').exists() and read(run/'checkpoints/state.json')['status']=='awaiting_labels'
    pending=ROOT/'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv';copy_new(OUT/'main/candidates_1000.csv',pending)
    ledger=read(OUT/'call_ledger.json');assert ledger['model_loads_attempted']<=4 and ledger['contexts_attempted']<=11000 and ledger['predicts_attempted']<=72000 and ledger['views_charged']<=576000
    result={'status':'PASS_LOCAL_INDEPENDENT_HANDOFF_PROJECTION','main_candidates':1000,'R_ids_and_full_sequences_unchanged':100,'original_v1_frozen_files_unchanged':9,
            'canonical_dataset_and_saved_inputs_equal':True,'frozen_source_files_verified':len(frozen_source),'original_v1_protocol_and_state_unchanged':True,'real_labels_received':0,'protocol_id':'PENDING_PROTOCOL','marker':'PARKED',
            'new_model_calls':0,'pending_dataset_CSV':str(pending),'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu,
            'CPU_scope':'Python parent process; PowerShell junction helpers are outside this CPU counter',
            'junction_helper_processes':junction_processes,'PowerShell_child_CPU_seconds':None if junction_processes else 0.0}
    (OUT/'local_handoff_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
