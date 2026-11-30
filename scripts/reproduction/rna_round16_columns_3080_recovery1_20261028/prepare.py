"""Zero-model recording checks and exact accepted-result admission."""
import ast,csv,json,shutil,sqlite3,threading,time
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,write

ACCEPTED=('COMPLETE','INHERITED_IDENTICAL_PIPELINE')
METRICS=('spearman','top10_recall','best10_regret','mae','rmse')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def recording_checks():
    folder=OUT/'checks';folder.mkdir(parents=True,exist_ok=False)
    target=folder/'read_shared_progress.json';write(target,{'ledger':{'attempts':1}})
    held=threading.Event();release=threading.Event()
    def reader(path):
        with path.open('r',encoding='utf-8') as stream:
            assert read_text_json(stream)['ledger']['attempts']==1
            held.set();release.wait(5)
    thread=threading.Thread(target=reader,args=(target,));thread.start();assert held.wait(2)
    timer=threading.Timer(.12,release.set);timer.start()
    try:retries=write(target,{'ledger':{'attempts':2}})
    finally:release.set();thread.join();timer.join()
    assert retries>0 and read(target)=={'ledger':{'attempts':2}}
    blocked=folder/'persistent_reader.json';write(blocked,{'ledger':{'attempts':1}})
    handle=blocked.open('r',encoding='utf-8');started=time.perf_counter();caught=None
    try:
        try:write(blocked,{'ledger':{'attempts':2}})
        except PermissionError as exc:caught=getattr(exc,'winerror',None)
    finally:handle.close()
    elapsed=time.perf_counter()-started
    assert caught==5 and elapsed<4 and read(blocked)=={'ledger':{'attempts':1}}
    assert read(blocked.with_suffix('.json.tmp'))=={'ledger':{'attempts':2}}
    write(OUT/'recording_checks.json',{'status':'PASS_WINDOWS_RECORDING_ONLY','short_reader_release_retry_count':retries,
        'one_ledger_increment_preserved':True,'persistent_denial_raises_winerror':caught,'persistent_denial_elapsed_seconds':elapsed,
        'model_calls':0,'scientific_runtime_invocations':0,'retry_scope':'Path.replace PermissionError WinError5 only; no model-call retry'})


def read_text_json(stream):return json.loads(stream.read())


def node(source,name):
    tree=ast.parse(source.read_text(encoding='utf-8'))
    return ast.dump(next(item for item in tree.body if isinstance(item,(ast.ClassDef,ast.FunctionDef)) and item.name==name),include_attributes=False)


def main():
    limits=read(CFG/'recovery_limits.json');oldtag=limits['original_report_tag'];oldcfg=ROOT/'configs/experiments'/oldtag;oldout=ROOT/'reports'/oldtag
    assert not (OUT/'reuse_admission.json').exists() and (ROOT/'runs'/limits['original_run_id']/'FAILED').exists()
    assert time.time()<limits['original_deadline_unix']
    for name in ['plan.json','background_frozen.json']:
        original=read(oldcfg/name);recovery=read(CFG/name)
        assert {k:v for k,v in original.items() if k!='tag'}=={k:v for k,v in recovery.items() if k!='tag'}
    original_source=ROOT/'scripts/reproduction'/oldtag
    assert node(original_source/'common.py','Runtime')==node(CFG.parents[2]/'scripts/reproduction'/limits['tag']/'common.py','Runtime')
    assert node(original_source/'background_worker.py','metrics')==node(CFG.parents[2]/'scripts/reproduction'/limits['tag']/'background_worker.py','metrics')
    write(OUT/'scientific_source_contract.json',{'status':'PASS_UNCHANGED_NUMERIC_RUNTIME_AND_METRICS','exact_model_and_inference_config':True,
        'Runtime_AST_identical':True,'metrics_AST_identical':True,'new_technical_model_calls':0})
    recording_checks()
    actual0=read(oldout/'background/worker0_FAILED.json')['ledger'];actual1=read(oldout/'background/worker1_progress.json')['ledger']
    assert actual0==limits['initial_worker_ledgers']['0'] and actual1==limits['initial_worker_ledgers']['1']
    assert read(oldout/'background/worker0_progress.json.tmp')['ledger']==actual0
    clock=read(oldout/'background/processes.json');assert clock['start_unix']==limits['original_start_unix'] and clock['deadline_unix']==limits['original_deadline_unix']
    active=read(ROOT/'data/active_dataset.json');assert active==limits['data_identity']
    frame=pd.read_csv(ROOT/active['path']);assert len(frame)==2004 and frame.candidate_id.is_unique and frame.Sequence.str.len().eq(149).all()
    expectations={}
    with (CFG/'reuse_expectations.csv').open(encoding='utf-8',newline='') as stream:
        for r in csv.DictReader(stream):expectations.setdefault(r['seed'],{})[r['unit']]=r
    splits=read(oldout/'shared_splits.json');write(OUT/'shared_splits.json',splits)
    background=OUT/'background';background.mkdir(exist_ok=False);count=0;completed=0;attempted=[];by_seed=[]
    for key,expected in expectations.items():
        source=oldout/'background/seeds'/key;target=background/'seeds'/key;target.mkdir(parents=True,exist_ok=False)
        split=read(source/'split.json');assert split['train']==splits[key]['train'] and split['test']==splits[key]['test']
        te=np.asarray(split['test']);assert split['candidate_id']==frame.candidate_id.iloc[te].tolist() and np.array_equal(split['truth'],frame.gbsa.to_numpy()[te])
        previous=sqlite3.connect((source/'predictions.sqlite').as_uri()+'?mode=ro',uri=True)
        rows=previous.execute('SELECT unit,kind,feature,state,metrics,cost,identifiable,length(prediction) FROM units').fetchall()
        accepted={r[0]:r for r in rows if r[3] in ACCEPTED};assert set(accepted)==set(expected)
        for unit,row in accepted.items():
            e=expected[unit];assert row[1]==e['kind'] and row[2]==e['feature'] and row[3]==e['state'] and row[7]>0
            assert bool(row[6])==(e['identifiable']=='True');metrics=json.loads(row[4])
            assert all(abs(metrics[k]-float(e[k]))<=1e-10 for k in METRICS)
        target_db=sqlite3.connect(target/'predictions.sqlite');previous.backup(target_db);previous.close()
        for row in rows:
            if row[3] not in ACCEPTED:attempted.append({'seed':int(key),'unit':row[0],'prior_state':row[3],'prior_call_charges_retained':True})
        target_db.execute("DELETE FROM units WHERE state NOT IN ('COMPLETE','INHERITED_IDENTICAL_PIPELINE')");target_db.commit();target_db.close()
        for file in source.iterdir():
            if file.is_file() and file.name!='predictions.sqlite' and not file.name.endswith(('-wal','-shm','-journal','.tmp')):shutil.copyfile(file,target/file.name)
        is_done=(target/'COMPLETE.json').exists()
        if is_done:
            audit=read(target/'array_audit.json');assert audit['status']=='PASS_SAVED_ARRAYS' and audit['units']==4995 and len(accepted)==4995;completed+=1
        write(target/'IMPORTED_FROM_FAILED_RUN.json',{'run_id':limits['original_run_id'],'source':str(source.relative_to(ROOT)),
            'accepted_units':len(accepted),'existing_complete_seed_audit_reused':is_done,'inherited_call_ledger_not_incremented_by_transfer':True})
        count+=len(accepted);by_seed.append({'seed':int(key),'accepted':len(accepted),'completed_seed':is_done})
    assert count==95451 and completed==18 and len(attempted)==2
    write(OUT/'unaccepted_prior_attempts.json',attempted)
    write(OUT/'reuse_admission.json',{'status':'PASS_ACCEPTED_RESULT_REUSE','accepted_outputs':count,'completed_seed_audits_reused':completed,
        'previous_partial_saved_array_audit':limits['preexisting_saved_record_review'],'metadata_metric_source_comparisons':count,
        'exact_split_candidate_truth_verified':True,'by_seed':by_seed,'initial_worker_ledgers':limits['initial_worker_ledgers'],
        'original_start_unix':limits['original_start_unix'],'deadline_unix':limits['original_deadline_unix'],
        'prior_failed_attempts_charged':True,'source_failure_package_unchanged':True,'model_calls':0})


if __name__=='__main__':main()
