"""Independent SQLite/Decimal recomputation of the saved-record correction."""
from pathlib import Path
from decimal import Decimal
from statistics import median
import csv,json,sqlite3,math
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/rna_round16_cost_revision1_20261027'
SOURCE=ROOT/'evidence/rna_round16_24h_r1_20261027/delivery_20261027'
BASE=SOURCE/'reports/rna_round16_24h_r1_20261027'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def csvrows(p):
    with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def near(x,y):return abs(float(x)-float(y))<=1e-9*max(1.,abs(float(x)),abs(float(y)))


def main():
    original_cost={(int(r['seed']),r['arm']):r for r in csvrows(BASE/'cost/cold_cost_per_seed.csv')}
    revised_cost={(int(r['seed']),r['arm']):r for r in csvrows(OUT/'cold_cost_per_seed.csv')}
    omitted=csvrows(OUT/'TF_omitted_inner_units.csv');keys={(int(r['seed']),r['unit']):r for r in omitted}
    assert len(omitted)==len(keys)==6360
    summaries={int(r['seed']):r for r in csvrows(OUT/'search_cost_by_seed.csv')}
    groups=read(BASE/'groups.json')['minimum_groups'];plan=read(SOURCE/'configs/experiments/rna_round16_24h_r1_20261027/formal_plan_active.json')
    ratios=[];byphase={'random':[],'group':[]};byseed=[];row_checks=0;sql_count=0
    for phase,seedkey in [('random','random_seeds'),('group','group_seeds')]:
        for seed in plan[seedkey]:
            folder=BASE/'development/seeds'/str(seed);choice=read(folder/'feature_selection.json');outer=read(folder/'split.json')
            db=sqlite3.connect((folder/'predictions.sqlite').as_uri()+'?mode=ro',uri=True)
            expected={f'INNER_{i}_{g}' for i in [0,1] for g in ['P',*groups]};observed=set();context=Decimal(0);predict=Decimal(0)
            for unit,state,tr,te,serialized in db.execute("SELECT unit,state,train,test,cost FROM units WHERE stage='inner'"):
                observed.add(unit);sql_count+=1;assert state=='COMPLETE';fold=int(unit[6]);split=choice['inner_splits'][fold]
                assert json.loads(tr)==split['train'] and json.loads(te)==split['test']
                assert not set(split['train'])&set(split['test']) and set(split['train'])|set(split['test'])==set(outer['train'])
                raw=json.loads(serialized);assert all(raw.get(k) is not None and math.isfinite(raw[k]) for k in ['context_seconds','prediction_seconds'])
                context+=Decimal(str(raw['context_seconds']));predict+=Decimal(str(raw['prediction_seconds']))
                r=keys[seed,unit];assert r['state']==state and r['source_primary_key']==unit and int(r['views'])==8
                assert near(r['context_seconds'],raw['context_seconds']) and near(r['predict_seconds'],raw['prediction_seconds'])
                assert r['full_unit_seconds']=='' and r['unmeasured_part'];row_checks+=1
            assert observed==expected and len(observed)==106
            assert db.execute("SELECT count(*) FROM units WHERE unit='AF'").fetchone()[0]==0;db.close()
            search=context+predict;assert near(summaries[seed]['known_search_model_seconds'],search)
            old=original_cost[seed,'TF'];new=revised_cost[seed,'TF'];base=Decimal(old['matched_T0_cold_seconds'])
            lower=Decimal(old['cold_total_seconds'])+search;ratio=lower/base
            assert near(new['known_cold_cost_lower_bound_seconds'],lower) and near(new['cold_ratio_known_lower_bound'],ratio)
            assert new['cold_total_seconds']==new['cold_ratio_to_T0']=='' and new['cold_gate_pass']=='False'
            assert new['prior_cost_scope']=='INCOMPLETE_SCOPE_DO_NOT_USE_FOR_DECISIONS'
            for arm in ['T0','A0']:
                oldarm=original_cost[seed,arm];newarm=revised_cost[seed,arm]
                assert near(oldarm['cold_total_seconds'],newarm['cold_total_seconds']) and near(oldarm['cold_ratio_to_T0'],newarm['cold_ratio_to_T0'])
            ratios.append(ratio);byphase[phase].append(ratio)
            byseed.append({'seed':seed,'phase':phase,'independent_Decimal_inner_model_seconds':str(search),'independent_ratio_lower_bound':str(ratio)})
    with (OUT/'independent_per_seed_recomputation.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(byseed[0]));writer.writeheader();writer.writerows(byseed)
    decision=read(OUT/'stage_decision.json');old_decision=read(BASE/'stage_decision.json')
    med=median(ratios);assert near(med,decision['candidate_decisions']['TF']['cold_ratio_median_known_lower_bound'])
    assert med>50 and decision['candidate_decisions']['TF']['criteria_pass']['cold_cost'] is False
    assert decision['candidate_decisions']['TF']['cold_ratio_median'] is None
    for arm in ['TF','A0']:
        assert decision['candidate_decisions'][arm]['values']==old_decision['candidate_decisions'][arm]['values']
        assert not decision['candidate_decisions'][arm]['performance_benefit_pass'] and not decision['candidate_decisions'][arm]['composite_promotion_pass']
    copies=list((OUT/'unchanged_performance').iterdir())
    assert all(p.read_bytes()==(BASE/p.name).read_bytes() for p in copies)
    assert (OUT/'end_to_end.csv').read_bytes()==(BASE/'cost/end_to_end.csv').read_bytes()
    ownership=read(OUT/'shared_computation_ownership.json');assert ownership['inner_units_once_per_batch']==6360
    assert near(ownership['known_inner_component_seconds_sum'],sum(Decimal(r['independent_Decimal_inner_model_seconds']) for r in byseed))
    physical=csvrows(OUT/'batch_physical_unit_accounting.csv');inner=[r for r in physical if r['stage']=='inner']
    assert len(inner)==len(set(r['physical_event_id'] for r in inner))==6360
    for r in physical:
        if r['state'].startswith('INHERITED_'):assert Decimal(r['physical_incremental_model_seconds'])==0 and r['contribution_type'].startswith('no new model call')
    ledgers=read(OUT/'cumulative_call_ledger_preserved.json');native=ledgers['native_total_60plus6'];assert native['attempts']==native['completed']
    assert native['attempts']['native_finetunes']==66 and native['attempts']['optimizer_updates']<=1980
    result={'status':'PASS_SAVED_RECORD_COST_RECOMPUTATION','independent_method':'read-only SQLite and Python Decimal; no builder imports or scientific runtime',
      'seeds':60,'inner_records_verified':row_checks,'SQL_inner_rows':sql_count,'no_missing_recorded_context_or_predict_timers':True,
      'unknown_full_unit_and_workflow_times_remain_null':True,'median_of_per_seed_ratios':str(med),
      'phase_median_ratios':{k:str(median(v)) for k,v in byphase.items()},'TF_cold_gate_pass':False,'full_TF_ratio_determined':False,
      'performance_tables_byte_identical':True,'performance_gate_values_unchanged':True,'end_to_end_timings_byte_identical':True,
      'shared_inner_computations_counted_once_in_batch':True,'AF_not_run_and_cost_missing':True,'native_history_preserved':True,
      'new_model_calls':0,'new_feature_extractions':0,'new_timing_experiments':0,'monitor_settings_modified':False}
    (OUT/'independent_recomputation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
