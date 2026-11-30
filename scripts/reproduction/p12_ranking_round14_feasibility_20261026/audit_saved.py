"""Independent NumPy-only review of saved synthetic evidence and cost extrapolation."""
from __future__ import annotations

import ast, csv, json, math, statistics, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
TAG='p12_ranking_round14_feasibility_20261026'
RUN=ROOT/'evidence'/TAG/'runs'/TAG
DATA=RUN/'checkpoints'
OUT=ROOT/'reports'/TAG


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def max_difference(a,b):
    return max(float(np.max(np.abs(a[k]-b[k]))) for k in a.files)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checks={};details={}
    ledger=read(DATA/'ledger.json');inputs=np.load(DATA/'synthetic_inputs.npz')
    expected_codes=np.random.default_rng(202610261401).integers(0,4,(2004,12))
    expected_y=np.random.default_rng(202610261402).standard_normal(2004)
    checks['fixed_input_generation']=bool(np.array_equal(inputs['codes'],expected_codes) and np.array_equal(inputs['y'],expected_y)
        and np.array_equal(inputs['x'],np.eye(4,dtype=np.float32)[expected_codes].reshape(2004,48)))
    checks['runner_completion']=read(RUN/'DONE')['acceptance_ok'] and not (RUN/'FAILED').exists()
    checks['exact_call_budget']=ledger['actual_counts']=={'training_forwards':4800,'training_exposures':614400,'inference_forwards':12,'loss_autograd_attempts':8}
    checks['all_actions_returned_zero']=len(ledger['actions'])==17 and all(a['returncode']==0 for a in ledger['actions'])
    checks['GPU_phase_below_900_seconds']=ledger['GPU_model_process_wall_seconds']<=900
    checks['host_process_tree_below_16_GiB']=ledger['host_process_tree_peak_RSS_GiB']<=16
    checks['no_other_models']=ledger['TabICL_contexts']==ledger['tree_fits']==ledger['encoder_calls']==0

    loss_rows=read(DATA/'loss_checks/result.json')['loss_checks']
    for row in loss_rows:
        y=np.array(row['labels_float64'],dtype=np.float64);s=np.array(row['values'],dtype=np.float64)
        gradient=np.zeros(len(y));losses=[]
        for i in range(len(y)):
            for j in range(i+1,len(y)):
                if y[i]==y[j]:continue
                direction=1. if y[i]<y[j] else -1.
                margin=direction*(s[j]-s[i])
                losses.append(float(np.logaddexp(0.,-margin)))
                derivative=direction*np.exp(-np.logaddexp(0.,margin))
                gradient[i]+=derivative;gradient[j]-=derivative
        if losses:gradient/=len(losses)
        expected=float(np.mean(losses)) if losses else 0.
        checks['loss_gradient_'+row['case']]=bool(len(losses)==row['valid_pairs'] and
            np.isclose(expected,row['loss'],atol=1e-5,rtol=1e-5) and np.allclose(gradient,row['gradient'],atol=1e-5,rtol=1e-5))
    tie=next(r for r in loss_rows if r['case']=='all_tie')
    checks['zero_pair_AdamW_step_executed']=tie['adamw_step']==1 and np.allclose(tie['after_adamw'],np.array(tie['values'])*(1-.001*.01),atol=1e-5,rtol=1e-5) and not np.array_equal(tie['after_adamw'],tie['values'])
    near=next(r for r in loss_rows if r['case']=='near_tie')
    checks['float64_tie_before_float32']=np.float32(near['labels_float64'][0])==np.float32(near['labels_float64'][1]) and near['valid_pairs']==1

    schedule_rng=np.random.default_rng(1510010+10_000_000)
    schedule=np.stack([schedule_rng.choice(1603,128,replace=False) for _ in range(1200)])
    base_rng=None;initial=None;fit_results={};trace_by_name={}
    for name in ['M_primary','R_primary','M_repeat','R_repeat']:
        r=read(DATA/name/'result.json');fit_results[name]=r
        arrays=np.load(DATA/name/'training_arrays.npz');weights=np.load(DATA/name/'initial_parameters.npz')
        final=np.load(DATA/name/'final_parameters.npz')
        trace=read(DATA/name/'training_trace.json');trace_by_name[name]=trace
        checks[name+'_parameters']=sum(weights[k].size for k in weights.files)==14593
        checks[name+'_initial_shared']=True if initial is None else all(np.array_equal(initial[k],weights[k]) for k in initial.files)
        if initial is None:initial=weights
        checks[name+'_exact_schedule']=np.array_equal(arrays['schedule'],schedule)
        checks[name+'_dropout_stream']=True if base_rng is None else np.array_equal(base_rng,arrays['dropout_cuda_rng'])
        if base_rng is None:base_rng=arrays['dropout_cuda_rng']
        checks[name+'_training_counts']=r['updates']==r['training_forwards']==r['dropout_calls']==1200 and r['sequence_exposures']==153600 and r['dropout_probability']==.1
        checks[name+'_trace']=len(trace)==1200 and [r['update'] for r in trace]==list(range(1,1201)) and all(np.isfinite(r['loss']) and np.isfinite(r['gradient_norm_before_clip']) for r in trace)
        checks[name+'_clip_count']=sum(r['gradient_norm_before_clip']>5. for r in trace)==r['gradient_clipped_steps']
        train=inputs['x'][:1603].astype(np.float64)
        mean=train.mean(0);std=train.std(0);std[std==0]=1
        checks[name+'_train_only_scaler']=np.allclose(mean,arrays['x_mean'],atol=1e-12,rtol=1e-12) and np.allclose(std,arrays['x_scale'],atol=1e-12,rtol=1e-12)
        checks[name+'_not_whole_table_statistics']=not np.allclose(arrays['x_mean'],inputs['x'].mean(0,dtype=np.float64),atol=1e-12,rtol=1e-12)
        checks[name+'_memory_below_8_GiB']=r['GPU_peak_reserved_GiB']<=8
        if name[0]=='M':
            checks[name+'_train_only_target_stats']=np.allclose(arrays['target_stats'],[expected_y[:1603].mean(),expected_y[:1603].std(ddof=0)],atol=1e-12,rtol=1e-12)
        else:
            seen=np.zeros((1603,1603),bool);exposures=0
            for rows in schedule:
                a,b=np.triu_indices(128,1)
                valid=expected_y[rows[a]]!=expected_y[rows[b]]
                left=np.minimum(rows[a[valid]],rows[b[valid]])
                right=np.maximum(rows[a[valid]],rows[b[valid]])
                seen[left,right]=True;exposures+=len(left)
            packed=np.unpackbits(arrays['seen_pairs_packed'])[:1603*1602//2]
            expected_seen=seen[np.triu_indices(1603,1)]
            checks[name+'_pair_recount']=bool(exposures==r['valid_pair_presentations'] and int(seen.sum())==r['distinct_valid_pairs'] and np.array_equal(packed,expected_seen) and r['zero_pair_steps']==0)
        if name.endswith('repeat'):
            base=name[0]+'_primary';before=np.load(DATA/base/'final_parameters.npz')
            checks[name+'_final_state_repeat']=all(np.allclose(before[k],final[k],atol=1e-5,rtol=1e-5) for k in before.files)
            details[name+'_final_state_max_abs_difference']=max_difference(before,final)
            checks[name+'_trajectory_repeat']=bool(np.allclose([[x['loss'],x['gradient_norm_before_clip']] for x in trace_by_name[base]],[[x['loss'],x['gradient_norm_before_clip']] for x in trace],atol=1e-5,rtol=1e-5))

    for name in fit_results:
        stats=np.load(DATA/name/'training_arrays.npz')
        for query in ['query401','single','changed401']:
            item=np.load(DATA/(name+'_'+query)/'prediction.npz')
            result=read(DATA/(name+'_'+query)/'result.json')
            q=expected_codes[1603:].copy()
            if query=='single':q=q[:1]
            if query=='changed401':q[:,0]=(q[:,0]+1)%4
            expected=np.eye(4,dtype=np.float32)[q].reshape(len(q),48)
            checks[name+'_'+query+'_legal_P12']=np.array_equal(expected,item['x'])
            checks[name+'_'+query+'_statistics_unchanged']=np.array_equal(stats['x_mean'],item['x_mean']) and np.array_equal(stats['x_scale'],item['x_scale']) and np.array_equal(stats['target_stats'],item['target_stats'])
            checks[name+'_'+query+'_one_eval_forward']=result['inference_forwards']==1 and result['query_labels_accepted']==False
            checks[name+'_'+query+'_finite']=bool(np.isfinite(item['prediction']).all())
            if name[0]=='M':
                mu,sigma=stats['target_stats']
                checks[name+'_'+query+'_inverse_transform']=np.allclose(item['prediction'],item['raw_network_score']*sigma+mu,atol=1e-5,rtol=1e-5)
            else:checks[name+'_'+query+'_ranking_score']=np.array_equal(item['prediction'],item['raw_network_score'])
            if name.endswith('repeat'):
                base=np.load(DATA/(name[0]+'_primary_'+query)/'prediction.npz')
                difference=float(np.max(abs(base['prediction']-item['prediction'])))
                details[name+'_'+query+'_max_abs_difference']=difference
                checks[name+'_'+query+'_repeat']=np.allclose(base['prediction'],item['prediction'],atol=1e-5,rtol=1e-5)
    selection=read(DATA/'selection_checks.json')
    checks['selection_complete_grid_ties_and_failure']=selection['selected']==2 and all(selection['missing_failed_nonfinite_rejected']) and selection['extra_model_fits']==0
    tree=ast.parse((ROOT/'scripts/reproduction'/TAG/'worker.py').read_text(encoding='utf-8'))
    prediction_function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='predict')
    checks['predict_signature_no_query_labels']=not any('label' in arg.arg for arg in prediction_function.args.args)
    checks['predict_source_does_not_read_y']=not any(isinstance(n,ast.Subscript) and isinstance(n.slice,ast.Constant) and n.slice.value=='y' for n in ast.walk(prediction_function))
    checks={k:bool(v) for k,v in checks.items()}
    audit={'status':'INDEPENDENT_SAVED_ARRAY_AUDIT_PASS' if all(checks.values()) else 'INDEPENDENT_AUDIT_FAILED',
           'checks':checks,'check_count':len(checks),'details':details,
           'new_model_calls':0,'torch_imported': 'torch' in sys.modules,
           'limits':'Numerical synthetic feasibility only; no real GBSA performance or inner model-selection experiment.'}
    save('independent_audit.json',audit)
    assert all(checks.values()),[k for k,v in checks.items() if not v]
    assert 'torch' not in sys.modules

    actions={r['name']:r for r in ledger['actions']}
    components=[]
    for name in actions:
        r=read(DATA/name/'result.json')
        row={'unit':name,'kind':actions[name]['mode'],'complete_process_wall_seconds':actions[name]['full_process_wall_seconds'],
             'recorded_CPU_body_seconds':r['CPU_seconds'],'process_wall_inside_worker_seconds':r['process_wall_seconds'],
             'host_peak_RSS_GiB':r['host_peak_RSS_GiB'],'GPU_peak_allocated_GiB':r['GPU_peak_allocated_GiB'],
             'GPU_peak_reserved_GiB':r['GPU_peak_reserved_GiB']}
        for k,v in r.items():
            if k.endswith(('_wall_seconds','_CPU_seconds','_CUDA_ms','_CUDA_event_ms','_CUDA_event_intervals_ms')):row[k]=v
        components.append(row)
    cols=list(dict.fromkeys(k for r in components for k in r))
    with (OUT/'component_costs.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(components)

    history=list(csv.DictReader((ROOT/'reports/ernie_round13_B_recovery1_20261026/component_costs.csv').open(encoding='utf-8')))
    def hist_stat(component,measure,condition=lambda r:True):
        a=[float(r['wall_seconds']) for r in history if r['component']==component and r['measure']==measure and condition(r) and r['wall_seconds']!='']
        return {'n':len(a),'mean':float(np.mean(a)),'median':float(np.median(a)),'max':max(a)}
    hist={'source':'reports/ernie_round13_B_recovery1_20261026/component_costs.csv',
          'T_fit':hist_stat('TabICL','fit',lambda r:'_T_resource' in r['unit']),
          'T_prediction':hist_stat('TabICL','prediction',lambda r:'_T_resource' in r['unit'])}
    for member in ['CAT','RF','XGB']:
        hist[member+'_fit']=hist_stat('fixed_tree_reference','fit',lambda r:r['unit'].endswith('_'+member))
        hist[member+'_predict']=hist_stat('fixed_tree_reference','prediction',lambda r:r['unit'].endswith('_'+member))
        hist[member+'_preprocess']=hist_stat('fixed_tree_reference','preprocessing',lambda r:r['unit'].endswith('_'+member))
    cold=list(csv.DictReader((ROOT/'reports/ernie_round13_B_recovery1_20261026/cold_costs_by_seed.csv').open(encoding='utf-8')))
    hist['T_complete_cold']={'median':float(np.median([float(r['T_complete_cold_seconds']) for r in cold])),'max':max(float(r['T_complete_cold_seconds']) for r in cold)}
    fit_mean={g:float(np.mean([actions[g+'_'+r]['full_process_wall_seconds'] for r in ['primary','repeat']])) for g in ['M','R']}
    fit_max={g:max(actions[g+'_'+r]['full_process_wall_seconds'] for r in ['primary','repeat']) for g in ['M','R']}
    train_mean={g:float(np.mean([fit_results[g+'_'+r]['training_wall_seconds'] for r in ['primary','repeat']])) for g in ['M','R']}
    prediction_actions=[r['full_process_wall_seconds'] for r in ledger['actions'] if r['mode']=='predict']
    pred_mean=float(np.mean(prediction_actions));pred_max=max(prediction_actions)
    mlp_seconds=858*(fit_mean['M']+fit_mean['R'])+1728*pred_mean
    t_seconds=66*hist['T_complete_cold']['median']+6*hist['T_prediction']['median']
    tree_seconds=60*sum(hist[m+'_fit']['mean']+hist[m+'_preprocess']['mean'] for m in ['CAT','RF','XGB'])+126*sum(hist[m+'_predict']['mean'] for m in ['CAT','RF','XGB'])
    maximum_envelope=858*(fit_max['M']+fit_max['R'])+1728*pred_max+t_seconds+tree_seconds
    costs={'status':'MEASURED_SYNTHETIC_WITH_EXPLICIT_EXTRAPOLATION',
        'measured':{'fit_complete_process_mean_seconds':fit_mean,'fit_complete_process_max_seconds':fit_max,
                    'training1200_mean_seconds':train_mean,'predict_complete_process_mean_seconds':pred_mean,
                    'predict_complete_process_max_seconds':pred_max,
                    'GPU_model_stage_wall_seconds':ledger['GPU_model_process_wall_seconds'],
                    'host_process_tree_peak_RSS_GiB':ledger['host_process_tree_peak_RSS_GiB'],
                    'GPU_peak_reserved_GiB':max(r['GPU_peak_reserved_GiB'] for r in components),
                    'CPU_body_seconds_sum':sum(r['recorded_CPU_body_seconds'] for r in components)},
        'historical_references_no_new_calls':hist,
        'formal_call_budget':{'MLP_fits':1716,'MLP_predicts':1728,'T_contexts':66,'T_predicts':72,'T_views':576,'tree_fits':180,'tree_predicts':378},
        'serial_fresh_process_extrapolation':{'MLP_seconds':mlp_seconds,'T_seconds':t_seconds,'tree_seconds':tree_seconds,
                    'total_seconds':mlp_seconds+t_seconds+tree_seconds,'max_observed_cost_envelope_seconds':maximum_envelope,
                    'formula':'858*(mean M fit + mean R fit) + 1728*mean predictor process + 66*historical T cold + 6*historical T prediction + tree preprocessing/fits/replays',
                    'interpretation':'Conservative process-per-fit and per-predict scenario; nested prediction double-loads are explicit, not asserted necessary.',
                    'not_measured':['other three optimizer settings','actual inner validation query sizes','real-label pair ties/gradients','group train-size variation','complete formal selection/storage/audit overhead']},
        'possible_resident_process_training_only_seconds':858*(train_mean['M']+train_mean['R']),
        'resident_estimate_scope':'Training-loop subtotal only, excludes startup, all predictions, preprocessing, references and audits; not a complete wall forecast.',
        'proposed_formal_caps_not_authorization':{'whole_batch_hours':18,'GPU_model_stage_hours':16,'GPU_processes':1,'CPU_aux_workers_max':2,'training_workers_total_max':7,'host_RSS_GiB':16,'VRAM_GiB':8},
        'missing_values':{'full_interpreter_startup_CPU_seconds':None,'full_GPU_process_peak_including_context_GiB':None,'formal_all_grid_actual_wall_seconds':None},
        'cost_scope_notes':['Complete wall timing is parent launch through child exit and file output, includes Python startup/state restore/P12 and serialization.',
                            'CPU_seconds begins after module-level NumPy imports; startup CPU is missing, not zero.',
                            'CUDA event intervals include CPU/device idle gaps, not a kernel-only profiling total.',
                            'No extra warmup forward; resident prediction measurements are first forwards after restoring a resident model.',
                            'Windows/server file transport and report preparation are task overhead, not the defined Linux-local predictor endpoint.',
                            'Historical TabICL/tree timing uses prior real-data runs only as resource references; no model or label scoring was repeated.']}
    save('cost_summary.json',costs)
    save('stage_decision.json',{'status':'COMPLETE_SYNTHETIC_TECHNICAL_FEASIBILITY','implementation_usable':True,
          'independent_audit':audit['status'],'actual_counts':ledger['actual_counts'],
          'real_GBSA_efficacy_evaluated':False,'formal_development_started':False,'confirmation_started':False,
          'scientific_plan_changed':False,'round12':'CLOSED_FAILED_IMPLEMENTATION','round13':'COMPLETE_NO_PROMOTION',
          'remaining_issues':['Complete interpreter-startup CPU accounting is missing; add OS child rusage to future execution without new scientific calls.',
                              'Full GPU-process peak including the CUDA context is missing; allocator peak is recorded separately.',
                              'Actual formal nested orchestration and full-grid cost remain untested; review budget before any formal authorization.']})
    print(json.dumps({'audit':audit['status'],'checks':len(checks),'measured':costs['measured'],
                      'formal_serial_hours':(mlp_seconds+t_seconds+tree_seconds)/3600,
                      'max_envelope_hours':maximum_envelope/3600,'history':hist},indent=2))


if __name__=='__main__':main()
