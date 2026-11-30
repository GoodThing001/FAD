"""Local saved-array and scope review of a recovered column snapshot."""
from pathlib import Path
import argparse
import csv
import io
import json
import shutil
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata

ROOT=Path(__file__).resolve().parents[1]
TAG='rna_round16_columns_3080_20261027'
ACCEPTED={'COMPLETE','INHERITED_IDENTICAL_PIPELINE'}
METRICS=['spearman','top10_recall','best10_regret','mae','rmse']


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def metrics(y,p,indices):
    truth_order=np.lexsort((indices,np.round(y,12)))
    order=np.lexsort((indices,np.round(p,12)));k=int(np.ceil(len(y)/10))
    return {'spearman':0. if np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
        'top10_recall':len(set(truth_order[:k])&set(order[:k]))/k,
        'best10_regret':float(min(y[order[:10]])-min(y)),
        'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('recovery');args=parser.parse_args()
    recovery=(ROOT/args.recovery).resolve();saved=recovery/'saved'
    receipt=read(recovery/'recovery_receipt.json');assert receipt['status']=='COMPLETE_READ_ONLY_SNAPSHOT_RECOVERY'
    observation=read(saved/'snapshot_observation.json')
    out=ROOT/'reports/rna_round16_3080_failure_20261028'
    out.mkdir(parents=True,exist_ok=False)
    source=saved/'reports'/TAG;plan=read(saved/'configs/experiments'/TAG/'background_frozen.json')
    active=read(saved/'data/active_dataset.json');assert active==read(ROOT/'data/active_dataset.json')
    registry=pd.read_csv(saved/'data/registry.csv');assert active['dataset_id'] in registry.to_string(index=False)
    data=pd.read_csv(ROOT/active['path']);assert len(data)==2004 and data.candidate_id.is_unique
    cache=np.load(saved/'reports/rna_feature_adaptation_round16_20261027/features_canonical.npz')
    assert cache['candidate_id'].tolist()==data.candidate_id.tolist()
    ids=cache['feature_ids'].tolist();assert ids==plan['source_features'] and len(ids)==4946
    P=cache['P'];extra=cache['extra'];assert P.shape==(2004,48) and extra.shape==(2004,4946)
    local_catalog=ROOT/'reports/rna_feature_adaptation_round16_20261027/feature_catalog_canonical_generated.csv'
    shutil.copyfile(local_catalog,out/'existing_canonical_and_alias_catalog.csv')
    catalog=pd.read_csv(local_catalog,keep_default_na=False)
    assert set(ids)<=set(catalog.feature_id)
    write(out/'catalog_source.json',{'canonical_column_order':'recovered frozen source_features and saved feature_ids',
        'definition_and_alias_catalog':str(local_catalog.relative_to(ROOT)),
        'catalog_origin':'existing local Round16 canonical catalogue; not represented as a remote recovered file'})
    splits=read(source/'shared_splits.json')
    assert len(splits)==60 and sorted(int(k) for k in splits)==plan['random_seeds']+plan['group_seeds']
    main_reference=ROOT/'evidence/rna_round16_24h_r1_20261027/delivery_20261027/reports/rna_round16_24h_r1_20261027/development'
    exact_main_matches=0
    for key,item in splits.items():
        tr=np.array(item['train']);te=np.array(item['test'])
        assert len(set(tr)&set(te))==0 and len(tr)+len(te)==2004
        compare=main_reference/'seeds'/key/'split.json'
        if compare.exists():
            main=read(compare);assert main['train']==item['train'] and main['test']==item['test'];exact_main_matches+=1
        if item['phase']=='group':
            sequences=data['Sequence']
            assert set(sequences.iloc[tr].str.slice(114,119)).isdisjoint(set(sequences.iloc[te].str.slice(114,119)))
    assert exact_main_matches==60
    observed=[];costs=[];seed_rows=[];baselines=[];audits=[];raw_lookup={};captured_states={};checked=0;inherited=0
    for key,item in sorted(splits.items()):
        folder=source/'background/seeds'/key
        dbfile=folder/'predictions.sqlite';tr=np.array(item['train']);te=np.array(item['test']);truth=data.gbsa.to_numpy(float)[te]
        states={};seen={};done=(folder/'COMPLETE.json').exists();prior_audit=read(folder/'array_audit.json') if (folder/'array_audit.json').exists() else None
        if dbfile.exists():
            split=read(folder/'split.json');assert split['train']==item['train'] and split['test']==item['test']
            assert split['candidate_id']==data.candidate_id.iloc[te].tolist() and np.array_equal(split['truth'],truth)
            db=sqlite3.connect(dbfile.resolve().as_uri()+'?mode=ro',uri=True)
            base_record=db.execute("SELECT prediction,metrics FROM units WHERE unit='T0' AND state IN ('COMPLETE','INHERITED_IDENTICAL_PIPELINE')").fetchone()
            assert base_record is not None
            base=np.load(io.BytesIO(base_record[0]))['prediction'];base_metric=metrics(truth,base,te)
            baselines.append({'seed':int(key),'phase':item['phase'],**base_metric,'hardware':'RTX3080Ti','source':str(dbfile.relative_to(ROOT))})
            for unit,kind,feature,state,blob,stored,cost,identifiable in db.execute('SELECT * FROM units ORDER BY rowid'):
                states[state]=states.get(state,0)+1;seen[unit]=state
                captured_states[(int(key),unit)]=state
                assert unit=='T0' or (unit.startswith('ADD_') and feature==ids[int(unit[4:])]) or (unit.startswith('DROP_P_') and feature==str(int(unit[7:])))
                if state not in ACCEPTED:continue
                if done:
                    assert prior_audit['status']=='PASS_SAVED_ARRAYS' and prior_audit['units']==4995
                    calculated=json.loads(stored)
                    if not identifiable:inherited+=1
                else:
                    values=np.load(io.BytesIO(blob));pred=values['prediction'];raw=values['raw_views']
                    assert pred.shape==truth.shape and raw.shape==(8,len(te)) and np.isfinite(pred).all() and np.isfinite(raw).all()
                    assert np.allclose(raw.mean(0),pred,atol=1e-6,rtol=1e-6)
                    calculated=metrics(truth,pred,te);stored=json.loads(stored)
                    assert all(np.isclose(calculated[m],stored[m],atol=1e-10,rtol=1e-10) for m in METRICS)
                    if not identifiable:
                        assert state=='INHERITED_IDENTICAL_PIPELINE' and np.array_equal(pred,base)
                        assert (kind=='add' and np.ptp(extra[tr,int(unit[4:])])==0) or (kind=='drop' and np.ptp(P[tr,int(feature)])==0)
                        inherited+=1
                delta=calculated['spearman']-base_metric['spearman'] if identifiable and unit!='T0' else None
                row={'seed':int(key),'phase':item['phase'],'unit':unit,'kind':kind,'feature':feature,'state':state,
                    'identifiable':bool(identifiable),'n_train':len(tr),'n_test':len(te),**calculated,
                    'paired_spearman_delta':delta,
                    'paired_top10_recall_delta':calculated['top10_recall']-base_metric['top10_recall'] if delta is not None else None,
                    'paired_best10_regret_increase':calculated['best10_regret']-base_metric['best10_regret'] if delta is not None else None,
                    'paired_direction_this_seed':('positive' if delta>1e-12 else 'negative' if delta< -1e-12 else 'tie') if delta is not None else '',
                    'inference_status':'DESCRIPTIVE_SINGLE_SEED_ONLY' if delta is not None else 'BASELINE' if unit=='T0' else 'NOT_IDENTIFIABLE',
                    'pointwise_CI_low':None,'pointwise_CI_high':None,'simultaneous_CI_low':None,'simultaneous_CI_high':None,
                    'source_sqlite':str(dbfile.relative_to(ROOT))}
                observed.append(row);raw_lookup[(int(key),unit)]=row
                costs.append({'seed':int(key),'phase':item['phase'],'unit':unit,'state':state,**json.loads(cost),
                    'cost_scope':'saved warm-cache unit cost; shared feature extraction and asset preparation excluded'})
                checked+=1
            db.close()
        accepted=sum(value for state,value in states.items() if state in ACCEPTED)
        if done:assert accepted==4995 and prior_audit['status']=='PASS_SAVED_ARRAYS' and prior_audit['units']==4995
        audits.append({'seed':int(key),'snapshot_sqlite':dbfile.exists(),'saved_seed_complete':done,'saved_seed_audit':prior_audit})
        seed_rows.append({'seed':int(key),'phase':item['phase'],'planned_outputs':4995,'captured_accepted':accepted,
            'captured_attempted_not_accepted':states.get('ATTEMPTED',0),'not_captured':4995-sum(states.values()),
            'remaining_accepted_outputs':4995-accepted,'n_train':len(tr),'n_test':len(te),'saved_complete_marker':done,
            'saved_array_audit_pass':bool(prior_audit and prior_audit['status']=='PASS_SAVED_ARRAYS'),
            'scope_state':'COMPLETE_AUDITED_SEED' if done else 'PARTIAL_SNAPSHOT' if dbfile.exists() else 'NOT_CAPTURED_AT_SNAPSHOT'})
    assert checked==sum(sum(v for k,v in db['states'].items() if k in ACCEPTED) for db in observation['sqlite_snapshots'])
    obs=pd.DataFrame(observed);obs.to_csv(out/'captured_columns_per_seed.csv',index=False)
    pd.DataFrame(costs).to_csv(out/'captured_warm_cost_per_seed.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(out/'seed_scope.csv',index=False);pd.DataFrame(baselines).to_csv(out/'same_3080_T0.csv',index=False)
    write(out/'existing_seed_audits.json',audits)
    recipes=[('T0','baseline','')]+[(f'ADD_{j:04d}','add',name) for j,name in enumerate(ids)]+[(f'DROP_P_{j:02d}','drop',str(j)) for j in range(48)]
    fields=['seed','phase','unit','kind','feature','state','identifiable','n_train','n_test',*METRICS,
            'paired_spearman_delta','paired_top10_recall_delta','paired_best10_regret_increase','inference_status',
            'pointwise_CI_low','pointwise_CI_high','simultaneous_CI_low','simultaneous_CI_high']
    with (out/'all_299700_planned_units.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for key,item in sorted(splits.items()):
            for unit,kind,feature in recipes:
                row=raw_lookup.get((int(key),unit))
                if row is None:
                    state='ATTEMPTED_NOT_ACCEPTED' if captured_states.get((int(key),unit))=='ATTEMPTED' else 'NOT_CAPTURED_AT_SNAPSHOT'
                    row={'seed':int(key),'phase':item['phase'],'unit':unit,'kind':kind,'feature':feature,'state':state,
                         'n_train':len(item['train']),'n_test':len(item['test']),'inference_status':'NO_RESULT_AT_SNAPSHOT'}
                writer.writerow(row)
    coverage=[]
    for phase in ['random','group']:
        part=obs[obs.phase==phase]
        for unit,kind,feature in recipes[1:]:
            rows=part[part.unit==unit]
            coverage.append({'phase':phase,'unit':unit,'kind':kind,'feature':feature,'planned_seeds':30,
                'captured_seeds':len(rows),'identifiable_seeds':int(rows.identifiable.sum()),'missing_seeds':30-len(rows),
                'paired_mean_gain':None,'pointwise_CI_low':None,'pointwise_CI_high':None,
                'simultaneous_CI_low':None,'simultaneous_CI_high':None,'status':'INCOMPLETE_NO_30_SEED_COMPARISON'})
    pd.DataFrame(coverage).to_csv(out/'column_coverage_and_interval_availability.csv',index=False)
    ledger=[observation['observation'][f'worker{i}_progress.json']['ledger'] for i in range(2)]
    cumulative={k:sum(v[k] for v in ledger) for k in ledger[0]}
    write(out/'calls_resources_observed.json',{'observation_BJT':observation['started_BJT'],'worker_ledgers':ledger,'sum_at_observation':cumulative,
        'resources':observation['observation']['resources.json'],'gpu_csv':observation['gpu_csv'],'processes':observation['processes'],
        'deadline_unix':observation['observation']['processes.json']['deadline_unix'],
        'SQLite_and_progress_times_differ':'counts are not forced equal across independently timestamped snapshots; ATTEMPTED is not accepted',
        'new_model_calls_from_recovery':0})
    failures={k:v for k,v in observation['observation'].items() if 'FAILED' in k and v}
    complete=observation['observation']['COMPLETE.json'] is not None
    state='RUNNING_PARTIAL_SNAPSHOT' if not complete and not failures else 'PARTIAL_RECORDING_LAYER_FAILURE' if failures else 'COMPLETE_MARKER_REQUIRES_FULL_REVIEW'
    scope={'status':state,'snapshot_started_BJT':observation['started_BJT'],'snapshot_finished_BJT':observation['finished_BJT'],
        'dataset_id':active['dataset_id'],'planned_outputs':299700,'captured_accepted_outputs':checked,
        'missing_accepted_outputs':299700-checked,'completed_audited_seeds':sum(r['saved_complete_marker'] for r in seed_rows),
        'captured_random_seeds':int(obs[obs.phase=='random'].seed.nunique()),'captured_group_seeds':int(obs[obs.phase=='group'].seed.nunique()),
        'all_30_random_and_30_group_complete':False,'simultaneous_intervals_available':False,'new_model_calls':0,
        'new_features_extracted':0,'remote_files_written':0,'research_B_started':False,'new_monitor_created':False,
        'existing_failure_markers':failures,'main_5090_status':'CLOSED_NO_PROMOTION_WITH_COST_LOWER_BOUND',
        'column_3080_status':state,'original_full_round_complete':False,'full_background_group_deletions_complete':False,'AF_complete':False,
        'source_recovery':str(recovery.relative_to(ROOT)),'source_server_root':observation['remote_root'],'source_run_id':observation['run_id']}
    write(out/'scope_decision.json',scope)
    write(out/'independent_saved_array_review.json',{'status':'PASS_SAVED_RECORDS_PARTIAL_RUN','accepted_saved_records_recovered':checked,
        'newly_recomputed_partial_arrays':sum(r['captured_accepted'] for r in seed_rows if not r['saved_complete_marker']),
        'existing_completed_seed_audits_reused':sum(r['saved_complete_marker'] for r in seed_rows),
        'exact_5090_outer_index_matches':exact_main_matches,'candidate_ids_and_raw_truth_verified':True,
        'partial_units_eight_view_mean_and_five_metrics_recomputed':True,'identical_filtered_input_reuse_verified':inherited,
        'all_partial_CIs_missing_not_zero':True,'full_3080_batch_complete':False,'additional_model_calls':0})
    write(out/'artifact_index.json',{'snapshot':str(recovery.relative_to(ROOT)),'tables':sorted(p.name for p in out.glob('*.csv')),
        'scope_decision':'scope_decision.json','array_review':'independent_saved_array_review.json','original_run_unchanged':True})
    print(json.dumps({'out':str(out.relative_to(ROOT)),**scope},ensure_ascii=True))


if __name__=='__main__':main()
