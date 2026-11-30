"""Run the registered stages through the standard experiment runner."""
import argparse
from datetime import datetime, timezone, timedelta
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))

import numpy as np

from scripts.reproduction.spearman_gain_20261109_r1.protocol import (
    CFG, OUT, EVIDENCE, TAG, TASKS, CANDIDATES, FEATURES, FINAL_SEED, PFN, NUPACK, inputs,
    metrics, mix, paired, read, select_alpha, table, write,
)
from scripts.reproduction.spearman_gain_20261109_r1.worker import unit_folder

PACKAGE = 'scripts.reproduction.'+TAG
BASE_MODELS = ('T_B','P_B','T_C',*FEATURES)
BRIDGE = ('H0','HN','HS','HNS')


def unit(phase, item, arm, *, inner=None, recipe=None, no_query=False):
    d = item['D0'] if inner is None else inner['train']
    te = item.get('test',[]) if inner is None else inner['test']
    flow = recipe or arm
    train = list(d)
    if flow not in ('H0','HS','T_OLD'):
        train += item['N']
    if flow in ('HS','HNS','T_C'):
        train += item['S']
    return dict(phase=phase,task=item.get('task','FINAL'),split_seed=item['seed'],
                model_seed=item['seed'] if inner is None else inner['seed'],
                arm=arm,recipe=flow,train=train,test=[] if no_query else te)


def preflight_schedule(splits):
    dev = splits['development']
    all_group = dev['A_GROUP']+splits['confirmation']['A_GROUP']
    g = max(all_group,key=lambda s:len(s['test']))
    old = dev['OLD'][0]
    new = dev['NEW'][0]
    inner = max(old['inner'],key=lambda v:len(v['test']))
    result = [
        unit('preflight',old,'ICL_401',recipe='T_C'),
        unit('preflight',old,'ICL_535',recipe='T_C',inner=inner),
        unit('preflight',splits['final'],'ICL_668',recipe='T_C',inner=splits['final']['inner'][0]),
        unit('preflight',new,'ICL_180',recipe='T_C'),
        unit('preflight',g,'ICL_Amax',recipe='T_C'),
        unit('preflight',old,'ICL_49cols',recipe='FEAT_GG'),
    ]
    assert [len(s['test']) for s in result[:4]]==[401,535,668,180]
    return result,[unit('preflight',item,'PFN_'+item['task'],recipe='P_B') for item in (old,new,g)]


def sup_units(phase,item):
    return [unit(phase,item,f'SUP_{arm}_{fold}',recipe=arm,inner=inner)
            for fold,inner in enumerate(item['inner']) for arm in ('T_B','T_C')]


class Controller:
    def __init__(self,args):
        self.args = args
        self.plan = read(CFG/'protocol.json')
        self.splits = read(CFG/'shared_splits.json')
        _,frame,_,identity=inputs()
        assert identity==self.plan['input_sha256']
        self.ids = np.asarray([r['candidate_id'] for r in frame])
        self.y = np.asarray([float(r['gbsa']) for r in frame])
        self.groups = np.asarray([r['Sequence'][114:119] for r in frame])
        self.cost_path=OUT/'process_costs.json'
        self.costs=read(self.cost_path) if self.cost_path.exists() else []
        self.faults=[]
        self.metrics_by_phase={}
        self.started=time.perf_counter()
        self.output = Path(args.output)

    def process(self, name, argv, *, gpu=False):
        if any(x['name']==name and x['return_code']==0 for x in self.costs):
            return True
        pending=OUT/'active_process.json'
        assert not pending.exists(),'active_or_interrupted_child_requires_review'
        record=dict(name=name,GPU_model_worker=gpu,start_unix=time.time(),arguments=list(map(str,argv)))
        allowance=self.plan['deadline_unix']-time.time()
        if gpu:
            allowance=min(allowance,self.plan['finalization_model_seconds']-sum(
                x['wall_seconds'] for x in self.costs if x['GPU_model_worker']))
        if allowance<=0:
            raise RuntimeError('time_budget_exhausted')
        write(pending,record)
        previous = sum(x['name']==name for x in self.costs)
        log_name = f'{name}.resume{previous}.log' if previous else f'{name}.log'
        log=OUT/'logs'/log_name
        log.parent.mkdir(exist_ok=True,parents=True)
        if log.exists():
            raise RuntimeError('preserve_previous_worker_log:'+str(log))
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
        if not gpu:
            env['CUDA_VISIBLE_DEVICES']=''
        start=time.perf_counter()
        try:
            with log.open('xb') as stream:
                rc=subprocess.run(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                  timeout=allowance).returncode
        except subprocess.TimeoutExpired:
            rc=124
        record.update(return_code=rc,wall_seconds=time.perf_counter()-start,finish_unix=time.time())
        self.costs.append(record)
        write(self.cost_path,self.costs)
        pending.unlink()
        if rc:
            self.faults.append(dict(stage=name,return_code=rc,log=str(log.relative_to(ROOT)),
                                    tail=log.read_text(errors='replace')[-2500:]))
        return rc==0

    def model(self,name,phase,items,family='ICL'):
        if not items:
            return True
        schedule=OUT/'schedules'/f'{name}.json'
        if schedule.exists():
            assert read(schedule)==items
        else:
            write(schedule,items)
        exe=PFN if family=='PFN' else sys.executable
        return self.process(name,[exe,'-B','-m',PACKAGE+'.worker','--phase',phase,
                                  '--family',family,'--schedule',str(schedule)],gpu=True)

    def array(self,spec):
        folder=unit_folder(spec)
        record=read(folder/'complete.json')
        assert record['spec']==spec
        with np.load(folder/'predictions.npz') as p:
            te=np.asarray(spec['test'])
            assert np.array_equal(p['test'],te) and np.array_equal(p['test_ids'],self.ids[te])
            return p['test_ids'],p['prediction']

    def combine(self, phase, item, arm, left, right, weight, inner=None):
        spec=unit(phase,item,arm,recipe='T_B')
        if arm=='SUP':
            spec['train']=item['D0']+item['N']+item['S']
        folder=unit_folder(spec)
        if (folder/'complete.json').exists():
            assert read(folder/'complete.json')['spec']==spec
            return
        a,b=self.array(left),self.array(right)
        start=time.perf_counter()
        pred=mix(a,b,weight)
        te=np.asarray(item['test'])
        folder.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(folder/'predictions.npz',train=np.asarray(spec['train']),test=te,
                            test_ids=a[0],prediction=pred,truth=self.y[te])
        record=dict(spec=spec,metrics=metrics(self.y[te],pred,self.ids[te]),views=0,
                    components=[left,right],alpha=weight,
                    cost=dict(array_fusion_wall_seconds=time.perf_counter()-start))
        if inner is not None:
            record['inner_selection']=inner
        write(folder/'complete.json',record)

    def alpha(self,phase,item):
        args=[]
        schedule=sup_units(phase,item)
        for f in range(3):
            b,c=schedule[2*f:2*f+2]
            a,other=self.array(b),self.array(c)
            assert np.array_equal(a[0],other[0])
            te=np.asarray(b['test'])
            args.append((self.y[te],a[0],a[1],other[1]))
        return dict(**select_alpha(args),fold_units=schedule)

    def report_rows(self,phase,items,arms):
        records=[]
        for item in items:
            for arm in arms(item):
                spec=unit(phase,item,arm)
                folder=unit_folder(spec)
                if (folder/'complete.json').exists():
                    record=read(folder/'complete.json')
                    records.append(dict(task=item['task'],seed=item['seed'],arm=arm,status='COMPLETE',
                        test_rows=len(item['test']),train_rows=len(record['spec']['train']),**record['metrics']))
                else:
                    records.append(dict(task=item['task'],seed=item['seed'],arm=arm,status='MISSING',
                        test_rows=len(item['test']),train_rows=None,spearman=None,MAE=None,RMSE=None,
                        top10_recall=None,best10_regret=None,undefined_reason='missing_prediction'))
        table(OUT/f'{phase}_metrics.csv',records)
        self.metrics_by_phase[phase]=records
        return records

    def compare(self,records,task,arm,base,indices,tail):
        a=[x['spearman'] for x in records if x['task']==task and x['arm']==arm]
        b=[x['spearman'] for x in records if x['task']==task and x['arm']==base]
        return dict(task=task,candidate=arm,baseline=base,**paired(a,b,indices,tail))

    def bridge(self):
        items=self.splits['bridge']
        self.model('bridge_ICL','bridge',[unit('bridge',item,a) for item in items for a in BRIDGE])
        records=self.report_rows('bridge',items,lambda _:BRIDGE)
        stats={a:[r['spearman'] for r in records if r['arm']==a] for a in BRIDGE}
        historical=[self.plan['old_bridge_spearman'][str(i['seed'])] for i in items]
        available=all(v is not None for v in stats['H0'])
        delta=(np.asarray(stats['H0'])-historical) if available else None
        # The cross-device metric difference is retained per split, not rounded away.
        check=dict(old_mean=float(np.mean(historical)),actual_mean=float(np.mean(stats['H0'])) if available else None,
                   mean_difference=None if delta is None else float(delta.mean()),
                   maximum_seed_difference=None if delta is None else float(abs(delta).max()),
                   seed_differences=None if delta is None else delta.tolist(),historical_source=self.plan['historical_bridge_source'],
                   mean_absolute_tolerance=1e-6,within_mean_tolerance=bool(available and abs(delta.mean())<=1e-6),
                   same_index_order=True)
        indices=np.random.default_rng(2026110999).integers(0,30,(20000,30))
        comparisons=[self.compare(records,'bridge',a,b,indices,.025)
                     for a,b in (('HN','H0'),('HS','H0'),('HNS','HN'),('HNS','H0'))]
        interaction=None
        if all(v is not None for a in BRIDGE for v in stats[a]):
            interaction=float(np.mean(np.asarray(stats['HNS'])-stats['HN']-stats['HS']+stats['H0']))
        write(OUT/'bridge_decision.json',dict(historical_baseline_check=check,
            arm_mean={k:float(np.mean(v)) if all(x is not None for x in v) else None for k,v in stats.items()},
            comparisons=comparisons,interaction_mean=interaction))
        if not check['within_mean_tolerance']:
            self.faults.append(dict(stage='bridge',reason='H0_historical_mean_difference_requires_localization',**check))

    def development(self,pfn_ready,structural_ready):
        phase='development'
        items=[s for t in TASKS for s in self.splits[phase][t]]
        self.model('development_controls',phase,[unit(phase,s,a) for s in items
                   for a in (('T_B','T_OLD') if s['task']=='OLD' else ('T_B',))])
        if pfn_ready:
            self.model('development_PFN',phase,[unit(phase,s,'P_B') for s in items],'PFN')
        for item in items:
            b,p=[unit(phase,item,a) for a in ('T_B','P_B')]
            if all((unit_folder(v)/'complete.json').exists() for v in (b,p)):
                self.combine(phase,item,'F_B',b,p,.5)
        self.model('development_supplement',phase,[v for s in items
                   for v in [unit(phase,s,'T_C'),*sup_units(phase,s)]])
        for item in items:
            b,c=[unit(phase,item,a) for a in ('T_B','T_C')]
            if all((unit_folder(v)/'complete.json').exists() for v in [b,c,*sup_units(phase,item)]):
                info=self.alpha(phase,item)
                self.combine(phase,item,'SUP',b,c,info['alpha'],info)
        features=list(FEATURES) if structural_ready else ['FEAT_GG','FEAT_TRI']
        features=[a for a in features if structural_ready or (OUT/'sequence_features.npz').exists()]
        self.model('development_features',phase,[unit(phase,s,a) for s in items for a in features])
        records=self.report_rows(phase,items,lambda s:('T_B',*CANDIDATES)+(('T_OLD',) if s['task']=='OLD' else ()))
        indices=np.random.default_rng(2026110999).integers(0,30,(20000,30))
        comparisons=[self.compare(records,t,a,'T_B',indices,.05/18) for t in TASKS for a in CANDIDATES]
        companions=[self.compare(records,t,'SUP','T_C',indices,.025) for t in TASKS]
        companions.append(self.compare(records,'OLD','T_B','T_OLD',indices,.025))
        table(OUT/'paired_results.csv',comparisons+companions)
        lookup={(r['task'],r['candidate']):r for r in comparisons}
        valid=not self.faults and all(r['status']=='COMPLETE' and r['spearman'] is not None for r in records)
        decisions={}
        for a in CANDIDATES:
            old,new,g=[lookup[(t,a)] for t in TASKS]
            decisions[a]=dict(OLD_mean=old['mean'],OLD_low=old['low'],NEW_mean=new['mean'],A_GROUP_mean=g['mean'],
                              eligible=valid and old['mean']>=.005 and old['low']>0 and
                                       new['mean']>=-.01 and g['mean']>=-.01)
        eligible=[a for a in CANDIDATES if decisions[a]['eligible']]
        best=max((decisions[a]['OLD_mean'] for a in eligible),default=None)
        winner=next((a for a in eligible if decisions[a]['OLD_mean']>=best-1e-12),None)
        result=dict(status='SELECTED' if winner else 'COMPLETE_NO_PROMOTION' if valid else 'NOT_COMPLETE',
                    winner=winner,candidates=decisions,completed=sum(r['status']=='COMPLETE' for r in records),
                    expected=len(records),family=list(CANDIDATES),bonferroni_tail=.05/18)
        write(OUT/'development_decision.json',result)
        return result

    def confirmation(self,winner):
        phase='confirmation'
        items=[s for t in TASKS for s in self.splits[phase][t]]
        write(OUT/'confirmation_frozen_candidate.json',dict(winner=winner,protocol=self.plan['task'],
            registered_splits=str((CFG/'shared_splits.json').relative_to(ROOT)),rule='fixed_training_rule',
            final_seed=FINAL_SEED))
        icl=[];pfn=[]
        for item in items:
            icl.append(unit(phase,item,'T_B'))
            if item['task']=='OLD':
                icl.append(unit(phase,item,'T_OLD'))
            if winner in ('P_B','F_B'):
                pfn.append(unit(phase,item,'P_B'))
            elif winner=='SUP':
                icl += [unit(phase,item,'T_C'),*sup_units(phase,item)]
            else:
                icl.append(unit(phase,item,winner))
        self.model('confirmation_ICL',phase,icl)
        self.model('confirmation_PFN',phase,pfn,'PFN')
        for item in items:
            if winner=='F_B':
                b,p=[unit(phase,item,a) for a in ('T_B','P_B')]
                if all((unit_folder(v)/'complete.json').exists() for v in (b,p)):
                    self.combine(phase,item,'F_B',b,p,.5)
            if winner=='SUP':
                b,c=[unit(phase,item,a) for a in ('T_B','T_C')]
                if all((unit_folder(v)/'complete.json').exists() for v in [b,c,*sup_units(phase,item)]):
                    info=self.alpha(phase,item)
                    self.combine(phase,item,'SUP',b,c,info['alpha'],info)
        records=self.report_rows(phase,items,lambda s:('T_B',winner)+(('T_OLD',) if s['task']=='OLD' else ()))
        indices=np.random.default_rng(2026111000).integers(0,100,(20000,100))
        results=[self.compare(records,t,winner,'T_B',indices,.025) for t in TASKS]
        total=self.compare(records,'OLD',winner,'T_OLD',indices,.025)
        data=self.compare(records,'OLD','T_B','T_OLD',indices,.025)
        table(OUT/'confirmation_paired_results.csv',results+[total,data])
        if winner=='SUP':
            extra=[dict(task=s['task'],seed=s['seed'],arm='T_C',
                        spearman=read(unit_folder(unit(phase,s,'T_C'))/'complete.json')['metrics']['spearman'])
                   for s in items if (unit_folder(unit(phase,s,'T_C'))/'complete.json').exists()]
            if len(extra)==300:
                table(OUT/'confirmation_SUP_vs_T_C.csv',[self.compare(records+extra,t,winner,'T_C',indices,.025) for t in TASKS])
        valid=not self.faults and all(r['status']=='COMPLETE' and r['spearman'] is not None for r in records)
        old,new,group=results
        passes=dict(OLD_incremental=bool(valid and old['mean']>=.005 and old['low']>0),
                    OLD_total=bool(valid and total['mean']>0 and total['low']>0),
                    NEW_protection=bool(valid and new['low']>=-.01),
                    A_GROUP_protection=bool(valid and group['low']>=-.01))
        decision=dict(status='PASS_INTERNAL_GAIN_CONFIRMATION' if all(passes.values()) else
                     'COMPLETE_CONFIRMATION_NOT_PASSED' if valid else 'NOT_COMPLETE',
                     winner=winner,passes=passes,comparisons=results+[total,data],
                     completed=sum(r['status']=='COMPLETE' for r in records),expected=len(records))
        write(OUT/'confirmation_decision.json',decision)
        return decision

    def final_candidate(self,winner):
        phase='final'
        item=self.splits['final']
        if winner=='SUP':
            assert self.model('final_SUP_inner',phase,sup_units(phase,item))
            selected=self.alpha(phase,item)
            arms=['T_B']+(['T_C'] if selected['alpha']>0 else [])
        else:
            selected=None
            arms=['T_B','P_B'] if winner=='F_B' else [winner]
        fitted=[unit(phase,item,a,no_query=True) for a in arms]
        for family in ('ICL','PFN'):
            batch=[s for s in fitted if (s['arm']=='P_B')==(family=='PFN')]
            assert self.model('final_'+family,phase,batch,family)
        folder=OUT/'final_candidate'
        folder.mkdir(exist_ok=False)
        table(folder/'training_ids.csv',[dict(component=s['arm'],order=i,candidate_id=self.ids[j])
              for s in fitted for i,j in enumerate(s['train'])])
        write(folder/'recipe.json',dict(winner=winner,seed=FINAL_SEED,components=fitted,
              alpha=.5 if winner=='F_B' else selected['alpha'] if selected else None,
              alpha_selection=selected,TabICL=self.plan['TabICL'],TabPFN=self.plan['TabPFN'],
              features=self.plan['features'],input_sha256=self.plan['input_sha256'],
              reference=self.plan['reference'],feature_generation='reports/'+TAG+'/feature_generation.json',
              training_ids='training_ids.csv',query='one native batch, input order, raw gbsa mean',
              R_labels_used=False,new_external_score=None,deploy=False))
        (folder/'README.md').write_text(
            '科研候选使用 recipe.json 与 training_ids.csv 恢复上下文。'
            '按记录顺序读取已登记输入的 gbsa 作为训练目标。'
            '使用本轮 worker.py 中对应原生适配器，以固定 seed=20261030 建立上下文。'
            '预测输入为149nt序列，按本轮冻结坐标编码为P12或C12，单列候选仅附加其登记列。'
            '查询保持输入顺序，整批调用 predict 并返回原尺度均值。'
            '组合按 recipe.json 的 alpha 对齐序列后加权。'
            'NUPACK列使用 feature_generation.json 的参考结构及30°C原生设置。\n',encoding='utf-8')

    def run(self):
        OUT.mkdir(parents=True,exist_ok=True)
        EVIDENCE.mkdir(parents=True,exist_ok=True)
        write(self.output.parent/'checkpoints/state.json',dict(task=TAG,protocol=str(CFG/'protocol.json')))
        if not self.process('CPU_rules',[sys.executable,'-B','-m',PACKAGE+'.cpu_tests']):
            return 'NOT_COMPLETE'
        structural_ready=self.process('features',[NUPACK,'-B','-m',PACKAGE+'.feature_data'])
        icl,pfn=preflight_schedule(self.splits)
        write(CFG/'call_schedule.json',dict(preflight_ICL=icl,preflight_PFN=pfn,
              phase_order=['bridge','development_controls','development_PFN','development_F_B',
                           'development_T_C_SUP','development_features','conditional_confirmation','conditional_final'],
              bridge_contexts=120,development_contexts=1290,confirmation_max_contexts=2500,
              final_max_contexts=8,confirmation_rule='only unique qualifying candidate',
              budgets=self.plan['limits']))
        if not self.model('preflight_ICL','preflight',icl):
            return 'NOT_COMPLETE'
        pfn_ready=self.model('preflight_PFN','preflight',pfn,'PFN')
        frozen=dict(**self.plan,preflight={'ICL':'PASS','PFN':'PASS' if pfn_ready else 'FAILED'},
                    structure_features='COMPLETE' if structural_ready else 'UNAVAILABLE',
                    exact_partitions='shared_splits.json',call_schedule='call_schedule.json')
        if (CFG/'frozen_plan.json').exists():
            assert read(CFG/'frozen_plan.json')==frozen
        else:
            write(CFG/'frozen_plan.json',frozen)
        self.bridge()
        dev=self.development(pfn_ready,structural_ready)
        from scripts.reproduction.spearman_gain_20261109_r1.delivery import audit_decision
        audit_decision(self,'development',dev)
        if dev['winner'] is None:
            return dev['status']
        result=self.confirmation(dev['winner'])
        audit_decision(self,'confirmation',result)
        if result['status']=='PASS_INTERNAL_GAIN_CONFIRMATION':
            self.final_candidate(dev['winner'])
        return result['status']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    controller=Controller(args)
    result='NOT_COMPLETE'
    try:
        result=controller.run()
    except Exception as exc:
        controller.faults.append(dict(error=repr(exc),traceback=traceback.format_exc()))
        traceback.print_exc()
    from scripts.reproduction.spearman_gain_20261109_r1 import delivery
    try:
        result=delivery.finish(controller,result)
    except Exception as exc:
        result='NOT_COMPLETE'
        controller.faults.append(dict(stage='delivery_review',error=repr(exc),traceback=traceback.format_exc()))
        traceback.print_exc()
        delivery.report(controller,result)
    write(OUT/'execution_complete.json',dict(status=result,failures=controller.faults,
          finished_unix=time.time(),controller_wall_seconds=time.perf_counter()-controller.started))
    write(OUT/'progress.json',dict(status=result,time_unix=time.time()))
    if result=='NOT_COMPLETE':
        return 1
    table(controller.output,[dict(task=TAG,status=result)])
    checkpoint=controller.output.parent/'checkpoints/state.json'
    checkpoint.replace(controller.output.parent/'checkpoints/completed_state.json')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
