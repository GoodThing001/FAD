"""Freeze data, new paired splits and the complete two-arm schedule before scoring."""
from pathlib import Path
import sys,json,time,hashlib,re,shutil
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.common import CFG,OUT,TAG,read,write,seed32,representations
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.budget_contract import derive
def main():
    assert not CFG.exists() and not list((ROOT/'runs').glob(TAG+'*')) and not (OUT/'call_ledger.json').exists()
    CFG.mkdir();(ROOT/'evidence'/TAG).mkdir();start=1793242380.2429917
    active=read(ROOT/'data/active_dataset.json');data=pd.read_csv(ROOT/active['path']);registry=pd.read_csv(ROOT/'data/registry.csv');row=registry[registry.dataset_id==active['dataset_id']].iloc[0] if 'dataset_id' in registry else registry[registry.iloc[:,0]==active['dataset_id']].iloc[0]
    digest=hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest();assert digest.upper()==active['sha256'].upper()==str(row.iloc[5]).upper()
    assert len(data)==2004 and data.Sequence.is_unique and data.Sequence.str.len().eq(149).all() and np.isfinite(data.gbsa).all()
    old=read(ROOT/'configs/experiments/tabpfn35_native_recovery2_20261028/frozen_plan.json');plan={k:old[k] for k in ['dataset_id','data_path','data_sha256','positions_1based','target','direction','TabICL','TabPFN','executables','repeat_tolerance']};plan['executables'].pop('P')
    seeds=list(range(191001,191031));hits=[]
    for path in (ROOT/'configs/experiments').rglob('*'):
        if path.is_file() and path.suffix in ['.json','.csv','.md'] and CFG not in path.parents:
            found=sorted(set(int(v) for v in re.findall(r'\b1910(?:0[1-9]|[12][0-9]|30)\b',path.read_text(encoding='utf-8-sig',errors='replace'))))
            if found:hits.append({'source':str(path.relative_to(ROOT)),'seeds':found})
    assert not hits,hits
    write(OUT/'seed_occupancy.json',{'seeds':seeds,'checked_scope':'existing experiment configurations and registration; no performance read for occupancy','collisions':hits,'reserved_for':TAG})
    plan.update(task=TAG,status='FROZEN_BEFORE_SCORING',seeds=seeds,repeat_seeds=[seeds[0],seeds[14],seeds[29]],arms=['T','C'],initial_rows=200,pool_rows=1403,holdout_rows=401,batches=5,batch_rows=20,known_sizes=[200,220,240,260,280,300],seed_derivation={'algorithm':'SeedSequence([202610291900, seed, stream]).generate_state(1,dtype=uint32)[0]','split':0,'T':1,'C':2,'tie':'candidate_id ascending, no RNG draws'},bootstrap={'logical_seed':202610291903,'replicates':10000,'confidence':.95},gates={'mean_discovery_regret_benefit_min':.10,'CI_lower_above':0,'pool_top10_recall_delta_min':-.02,'common_T_spearman_delta_min':-.01,'median_full_replay_C_over_T_max':5},no_automatic_confirmation=True,no_monitoring=True,arm_order='T then C for even zero-based seed index; C then T for odd; repeat uses same index rule',cold_scope='one fresh process per context; full arm wall includes encoding, scheduling,6 states,5 complete batch submissions/returns,own holdout and records; cross evaluator separately',history_not_reopened=['round12','five_arm_KB','tabpfn35_native_recovery2_20261028'],unknown_categories='native -1 then supported missing NaN; finite final predictions required')
    splits=[]
    for seed in seeds:
        permutation=np.random.default_rng(seed32(seed,0)).permutation(2004);splits.append({'seed':seed,'initial':permutation[:200].tolist(),'pool':permutation[200:1603].tolist(),'holdout':permutation[1603:].tolist(),'model_uint32':{a:seed32(seed,i) for a,i in [('T',1),('C',2)]},'split_uint32':seed32(seed,0)})
    write(CFG/'shared_splits.json',splits)
    schedule=[]
    for arm in ['T','C']:
        for n,kinds in [(200,['pool','holdout','single','changed_pool']),(220,['pool'])]:schedule.append({'id':f'synthetic_{arm}_{n}','stage':'synthetic','seed':191000,'arm':arm,'selected_by':arm,'known_rows':n,'predict_kinds':kinds,'model_uint32':seed32(191000,1 if arm=='T' else 2)})
    for stage,sequence in [('main',seeds),('repeat',plan['repeat_seeds'])]:
        for seed in sequence:
            arms=['T','C'] if seeds.index(seed)%2==0 else ['C','T']
            for arm in arms:
                for n in plan['known_sizes']:schedule.append({'id':f'{stage}_{seed}_{arm}_{n}','stage':stage,'seed':seed,'arm':arm,'selected_by':arm,'known_rows':n,'predict_kinds':['pool','holdout'] if n<300 else ['holdout'],'model_uint32':seed32(seed,1 if arm=='T' else 2)})
            for evaluator in arms:
                selected='C' if evaluator=='T' else 'T';schedule.append({'id':f'{stage}_{seed}_{evaluator}_on_{selected}','stage':stage,'seed':seed,'arm':evaluator,'selected_by':selected,'known_rows':300,'predict_kinds':['holdout'],'model_uint32':seed32(seed,1 if evaluator=='T' else 2)})
    budget=derive(schedule,read(OUT/'command_validation/budget_contract.json'));write(CFG/'expected_completion.json',budget);write(CFG/'schedule.json',schedule)
    write(CFG/'limits.json',{'started_unix':start,'original_deadline_unix':start+129600,'GPU_stage_cap_seconds':86400,'active_wall_cap_seconds':129600,'contexts_cap':budget['attempt_caps']['contexts'],'predicts_cap':budget['attempt_caps']['predicts'],'logical_views_cap':budget['attempt_caps']['views'],'GPU_process_cap_GiB':28,'host_tree_RSS_cap_GiB':24,'GPU_processes':1,'CPU_auxiliary_threads':2,'time_basis':'fixed start before environment CPU verification, implementation, model actions and delivery; no reset; unmeasured pre-start reading time separate'})
    write(CFG/'frozen_plan.json',plan);write(CFG/'execution.json',{'name':TAG,'dataset_id':plan['dataset_id'],'entrypoint':'scripts/reproduction/'+TAG+'/launch.py','supports_log_dir':True,'arguments':{},'acceptance':{'expected_rows':60}})
    write(OUT/'data_identity.json',{'status':'PASS_ACTIVE_CANONICAL149NT','dataset_id':active['dataset_id'],'rows':2004,'unique_sequences':2004,'sequence_length':149,'positions':plan['positions_1based'],'target':'gbsa','formal_registry_sha256':digest,'source':active['path']})
    oldz=np.load(ROOT/'reports/tabpfn35_native_recovery1_20261028/synthetic_inputs.npz');codes=oldz['codes'].copy();codes[:200,0]=np.where(codes[:200,0]==3,2,codes[:200,0]);pool=np.arange(200,1603);first=pool[np.flatnonzero(codes[pool,0]==3)[0]];fixed=np.r_[first,pool[pool!=first][:19]]
    ref=read(ROOT/'data/latest_20261021/reference.json');reference=next(v for v in ref.values() if isinstance(v,str) and len(v)==149 and set(v)<=set('ACGU'))
    sequences=[]
    for code in codes:
        s=list(reference)
        for pos,base in zip(plan['positions_1based'],code):s[pos-1]='ACGU'[base]
        sequences.append(''.join(s))
    np.savez_compressed(OUT/'synthetic_inputs.npz',codes=codes,sequences=np.array(sequences),P12=np.eye(4,dtype=np.float32)[codes].reshape(2004,48),C12=np.array(list('ACGU'))[codes],y=oldz['labels'],initial=np.arange(200),pool=pool,holdout=np.arange(1603,2004),fixed_returned=fixed,ids=np.array([f'S{i:05d}' for i in range(2004)]))
    write(OUT/'preparation_receipt.json',{'models_called':0,'synthetic_source':'same saved independent synthetic inputs and labels used by prepared CPU verification; first200 site0 U replaced by G; fixed20 includes unseen U','base_input_label_logical_seeds':old['synthetic_seeds'],'current_reference_backbone':True,'pre_start_evidence_reading_seconds':None,'started_unix':start})
    source=ROOT/'scripts/reproduction/tabpfn35_native_recovery2_20261028/adapters.py';adapter=source.read_text(encoding='utf-8');adapter=adapter.replace('self.model.fit(x,y);self.t.cuda.synchronize()','self.model.fit(x,y);self.on_context_return();self.t.cuda.synchronize()');adapter=adapter.replace('t.cuda.synchronize()\n        finally:reg.translate_probs','t.cuda.synchronize();self.on_native_return()\n        finally:reg.translate_probs');adapter=adapter.replace('self.t.cuda.synchronize()\n        finally:rec.close()','self.t.cuda.synchronize();self.on_native_return()\n        finally:rec.close()')
    (ROOT/'scripts/reproduction'/TAG/'adapters.py').write_text(adapter,encoding='utf-8')
    write(OUT/'adapter_source_contract.json',{'source':str(source.relative_to(ROOT)),'changes':['relative common/recorder task namespace','callbacks count native fit and predict returns before adapter acceptance'],'native_configuration_unchanged':True})
    print(json.dumps({'task':TAG,'expected':budget,'seed_count':len(splits),'data_rows':len(data),'model_calls':0}))
if __name__=='__main__':main()
