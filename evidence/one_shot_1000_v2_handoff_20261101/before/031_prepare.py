"""Freeze feasible development and confirmation indices before any model call."""
import json
import shutil
import time
import numpy as np
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from .common import ROOT,TAG,V1,CFG,OUT,EVIDENCE,SCENARIOS,read,write,table,data,derived

def prepare():
    assert not (CFG/'frozen_plan.json').exists(),'existing_task_requires_identity_review'
    frame,keys,code_array,x,y,digest=data()
    cp=ROOT/'runs'/V1/'checkpoints';binding=read(cp/'protocol_binding.json');state=read(cp/'state.json')
    assert binding['protocol_id']=='PENDING_PROTOCOL' and binding['approved_protocols']==[]
    assert binding['measurement_submissions']==0 and state['measurement_submissions']==0 and state['new_labels']==0
    assert read(cp/'label_returns_v1/state.json')['received_total']==0
    assert not (cp/'label_returns_v1/R_revealed.json').exists()
    handoff=cp/binding['handoff_directory']
    for name in ['candidates_1000.csv','R100_frozen.json','measurement_order.csv']:
        assert (handoff/name).is_file()
    assert not any(r['gbsa'].strip() for r in __import__('csv').DictReader((handoff/'candidates_1000.csv').open(encoding='utf-8-sig')))
    write(EVIDENCE/'v1_admission.json',{'observed_unix':time.time(),'binding':binding,'state':state,'real_labels_received':0,'R_revealed':False,'handoff_directory':str(handoff),'prior_v2_runs':[]})
    started=time.time()
    plan={'tag':TAG,'dataset_id':'fad_latest_20261021','data_sha256':digest,'created_unix':started,
          'task_deadline_unix':started+72*3600,'GPU_process_tree_wall_seconds_max':48*3600,
          'limits':{'model_loads_attempted':4,'contexts_attempted':11000,'predicts_attempted':72000,'views_charged':576000,'risk_fits_attempted':800},
          'development_seeds':{'random_start':221001,'group_start':223001,'accepted_per_phase':30},
          'confirmation_seeds':{'random_start':225001,'group_start':227001,'accepted_per_phase':100},
          'scenarios':[{'initial':a,'query':b} for a,b in SCENARIOS],'methods':['R','G','D','V','E'],
          'random_seed_derivation':'SeedSequence([2026103101,outer_seed,stream]).generate_state(1,uint32)[0]',
          'streams':{'nested_permutation':0,'common_T':1,'R':'10+initial_size','V_subsets':'1000+initial_size*10+member','V_models':'2000+initial_size*10+member','E_OOF':'3000+initial_size','RF':'4000+initial_size'},
          'query_order':'12-site ACGU code; separate query set; blocks <=256','training_order':'candidate_id ascending',
          'geometry':{'distance':'unweighted Hamming12','objective':'mean w*(nearest_distance/12)^2','reference':'U in replay; independent UQ8192 in generation',
                      'weights':'D=1; V/E=1+average_rank01; constant risk=1','arithmetic':'exact int64 doubled average-rank numerators, common denominator; ties ACGU code',
                      'risk_dtype':'float64','prediction_aggregation':'native mean, saved native outputs without rounding'},
          'V':{'members':8,'fraction_without_replacement':.8,'variance_ddof':1},
          'E':{'folds':5,'risk_model':'RandomForestRegressor','n_estimators':200,'min_samples_leaf':10,'max_features':1.0,'bootstrap':True,'n_jobs':1},
          'bootstrap_replicates':10000,'confidence':.95,'random_noninferiority_margin':-.01,
          'generation_seed_streams':{'Q100000':2026103191,'A1024_B32':2026103192,'UQ8192':2026103193,'fallback_R900':2026103194,'constraint_R726':2026103195,'measurement_order':2026103196},
          'execution':{'GPU_index':1,'GPU_UUID':'GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2','GPU_limit_GiB':8,'RSS_limit_GiB':24,'CPU_threads':2,'max_task_GPU_model_processes':1,'model_processes':'one development, one confirmation, one generation; optional single preflight reserved','automatic_retry':False},
          'scope':{'real_measurements':False,'real_labels_intake':False,'R_reveal':False,'future_label_model_training':False},
          'remote_workspace':'/home/hzeng/project/FAD_ONE_SHOT_1000_PREDICT_GAIN_V2_20261031',
          'identity_root':'/home/hzeng/project/FAD_REFRESH_20261021',
          'python':'/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'}
    groups=np.asarray([k[:5] for k in keys]);indices=np.arange(2004);schedule={};rejected=[];identities=set()
    for stage,count,bases in [('development',30,{'random':221001,'group':223001}),('confirmation',100,{'random':225001,'group':227001})]:
        for phase,start in bases.items():
            accepted=0;seed=start
            while accepted<count:
                if phase=='random':train,test=train_test_split(indices,test_size=401,random_state=seed)
                else:
                    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(indices,groups=groups));train,test=indices[a],indices[b]
                reason=None
                if any(len(train)<a+b for a,b in SCENARIOS):reason='outer_training_rows_below_1400'
                identity=tuple(sorted(map(int,test)))
                if identity in identities:reason='duplicate_outer_holdout_identity'
                if reason:rejected.append({'stage':stage,'phase':phase,'seed':seed,'outer_train_rows':len(train),'reason':reason})
                else:
                    identities.add(identity);order=np.random.default_rng(derived(seed,0)).permutation(train)
                    h=sorted(map(int,test),key=lambda i:keys[i]);levels={}
                    for size,budget in SCENARIOS:
                        l=sorted(map(int,order[:size]),key=lambda i:frame[i]['candidate_id'])
                        u=sorted(map(int,order[size:]),key=lambda i:keys[i])
                        assert not set(l)&set(u) and not (set(l)|set(u))&set(h)
                        assert len(u)>=budget
                        if phase=='group':assert not set(groups[l])&set(groups[h]) and not set(groups[u])&set(groups[h])
                        levels[str(size)]={'L':l,'U':u,'budget':budget}
                    schedule[str(seed)]={'stage':stage,'phase':phase,'seed':seed,'H':h,'outer_train':sorted(map(int,train)),
                                         'permutation':order.tolist(),'levels':levels,'model_seed':derived(seed,1)}
                    accepted+=1
                seed+=1
    write(CFG/'frozen_plan.json',plan);write(CFG/'shared_splits.json',schedule);write(CFG/'excluded_splits.json',rejected)
    write(CFG/'seed_registration.json',{'registered_before_development_scores':True,'all_seeds':sorted(map(int,schedule)),'excluded':rejected,'disjoint_exact_holdout_identities':True})
    shutil.copyfile(ROOT/'configs/experiments'/V1/'scorer.json',CFG/'scorer.json')
    np.savez_compressed(OUT/'D0_inputs.npz',candidate_id=np.asarray([r['candidate_id'] for r in frame]),codes=np.asarray(keys),encoded=code_array,X=x,y=y)
    write(OUT/'D0_keys.json',keys)
    for stage in ['development','confirmation','candidates']:
        runid=TAG+('_'+stage if stage!='candidates' else '')
        config={'name':runid,'dataset_id':'fad_latest_20261021','entrypoint':f'scripts/reproduction/{TAG}/entrypoint.py',
                'arguments':{'stage':stage},'acceptance':{'expect_marker':'PARKED' if stage=='candidates' else 'DONE','expect_exit_code':3 if stage=='candidates' else 0}}
        write(CFG/(stage+'.json'),config)
    source=ROOT/'docs/项目记录/05_选样与标签量/Codex执行端_预测增益优先1000条候选v2_20261031.txt'
    shutil.copyfile(source,CFG/'authorized_execution.txt')
    write(OUT/'preparation.json',{'status':'PREPARED_NO_MODEL_CALLS','task_start_unix':started,'task_deadline_unix':plan['task_deadline_unix'],
                                'splits':len(schedule),'development_units':900,'maximum_confirmation_units':1800,'excluded_splits':len(rejected),'limits':plan['limits']})
    print(json.dumps(read(OUT/'preparation.json'),ensure_ascii=False))

if __name__=='__main__':prepare()
