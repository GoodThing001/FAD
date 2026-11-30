"""Complete once-only batches before oracle reveal and common holdout evaluation."""
import time
import numpy as np
from .common import ROOT,CFG,OUT,read,write,table,data,metrics,SCENARIOS,BatchOracle
from .acquisition import Visible,choose
from .decisions import development_choice,confirmation_choice

def execute(stage,runtime):
    frame,keys,code_array,x,y,digest=data();ids=np.asarray([r['candidate_id'] for r in frame])
    schedule=read(CFG/'shared_splits.json');records=[]
    selected_S=None if stage=='development' else read(OUT/'development_decision.json')['selected_S']
    methods=['R','G','D','V','E'] if stage=='development' else read(OUT/'development_decision.json')['confirmation_methods']
    stage_dir=OUT/stage;stage_dir.mkdir(exist_ok=False)
    units=[item for item in schedule.values() if item['stage']==stage]
    write(stage_dir/'stage_identity.json',{'stage':stage,'methods':methods,'selected_S':selected_S,'expected_final_units':len(units)*3*len(methods),'started_unix':time.time()})
    for outer_index,item in enumerate(units):
        seed=item['seed'];phase=item['phase'];h=np.asarray(item['H'],dtype=np.int64)
        for size,budget in SCENARIOS:
            start=time.time();cpu=time.process_time();spec=item['levels'][str(size)]
            l=np.asarray(spec['L'],dtype=np.int64);u=np.asarray(spec['U'],dtype=np.int64)
            folder=stage_dir/str(seed)/f'L{size}';folder.mkdir(parents=True,exist_ok=False)
            write(folder/'split.json',{'seed':seed,'phase':phase,'L':l,'U':u,'H':h,'budget':budget,'model_seed':item['model_seed']})
            view=Visible(code_array[l],y[l].copy(),ids[l],code_array[u],ids[u],code_array[u],ids[u])
            choices,initial,geometry,weights,denominators=choose(runtime,view,seed,size,budget,methods,folder/'selection',item['model_seed'])
            # Every selector has committed its entire batch before either query or holdout truth is read below.
            oracle=BatchOracle(y,u)
            revealed={method:oracle.reveal(u[selected],budget,folder/(method+'_submission.json')) for method,selected in choices.items()}
            initial_pred=initial.predict(code_array[h],ids[h],'H_evaluation');initial_metrics=metrics(y[h],initial_pred)
            np.savez_compressed(folder/'initial_evaluation.npz',candidate_id=ids[h],indices=h,truth=y[h],prediction=initial_pred)
            for method in methods:
                selected=u[choices[method]];new_labels=revealed[method]
                combined=np.r_[l,selected];labels=np.r_[y[l],new_labels];order=np.argsort(ids[combined],kind='stable')
                train=combined[order];labels=labels[order]
                model=runtime.fit(code_array[train],labels,ids[train],item['model_seed'],folder/method/'final_context')
                prediction=model.predict(code_array[h],ids[h],'H_evaluation');result=metrics(y[h],prediction)
                assert result['spearman'] is not None and initial_metrics['spearman'] is not None
                np.savez_compressed(folder/method/'evaluation.npz',candidate_id=ids[h],indices=h,truth=y[h],prediction=prediction,train_indices=train,selected_indices=selected)
                row={'stage':stage,'phase':phase,'seed':seed,'initial_size':size,'query_budget':budget,'method':method,'n_H':len(h),
                     **result,'initial_spearman':initial_metrics['spearman'],'learning_increment':result['spearman']-initial_metrics['spearman']}
                write(folder/method/'record.json',row);records.append(row);del model
            del initial,geometry,view
            table(OUT/(stage+'_metrics.csv'),records)
            write(folder/'COMPLETE.json',{'status':'COMPLETE_CELL','methods':methods,'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu})
            write(OUT/'progress.json',{'stage':stage,'completed_final_units':len(records),'total_final_units':len(units)*3*len(methods),'outer_seed':seed,
                  'outer_index':outer_index+1,'outer_count':len(units),'initial_size':size,'time_unix':time.time(),'ledger':runtime.ledger.values})
            print(f'{stage} {phase} seed={seed} L{size}: {len(records)}/{len(units)*3*len(methods)} final units',flush=True)
    assert len(records)==len(units)*3*len(methods)
    decision=development_choice(records) if stage=='development' else confirmation_choice(records,selected_S)
    write(OUT/(stage+'_decision.json'),decision)
    write(OUT/(stage+'_COMPLETE.json'),{'status':'COMPLETE_NUMERICAL_MATRIX','final_units':len(records),'decision':decision})
    return records,decision
