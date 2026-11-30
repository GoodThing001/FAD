"""Describe all predeclared auxiliary strata using completed saved evaluations."""
import collections
import csv
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import pearsonr,rankdata

ROOT=Path(__file__).resolve().parents[2]
TAG='one_shot_1000_predict_gain_v2_20261031'
OUT=ROOT/'reports'/TAG

def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def nearest(query,train):
    best=np.full(len(query),12,dtype=np.uint8)
    for start in range(0,len(train),512):
        distance=np.zeros((len(query),min(512,len(train)-start)),dtype=np.uint8)
        for k in range(12):distance+=query[:,k,None]!=train[None,start:start+512,k]
        best=np.minimum(best,distance.min(axis=1))
    return best

def result(y,p):
    return {'spearman':None if len(y)<20 or np.ptp(y)==0 or np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p)).statistic),
            'MAE':None if not len(y) else float(abs(y-p).mean()),'RMSE':None if not len(y) else float(np.sqrt(np.mean((y-p)**2)))}

def main():
    assert (OUT/'delivery_receipt.json').is_file(),'complete_main_delivery_required'
    start=time.time();cpu=time.process_time();z=np.load(OUT/'D0_inputs.npz');code=z['encoded'];keys=z['codes'];y=z['y']
    schedule=json.loads((ROOT/'configs/experiments'/TAG/'shared_splits.json').read_text(encoding='utf-8'))
    strata=[];discovery=[];frequencies=collections.defaultdict(lambda:{'seeds':set(),'unique_indices':set(),'test_rows_across_seeds':0})
    for item in schedule.values():
        stage=item['stage'];seed=item['seed'];phase=item['phase'];h=np.array(item['H']);hkeys=keys[h]
        for a in sorted({k[:5] for k in keys}):
            selected=[int(i) for i,k in zip(h,hkeys) if k[:5]==a];value=frequencies[stage,phase,a]
            if selected:value['seeds'].add(seed)
            value['unique_indices'].update(selected);value['test_rows_across_seeds']+=len(selected)
        for size in [200,400,800]:
            path=OUT/stage/str(seed)/f'L{size}';l=np.array(item['levels'][str(size)]['L']);u=np.array(item['levels'][str(size)]['U']);distance=nearest(code[h],code[l]);seen={k[:5] for k in keys[l]}
            initial=np.load(path/'initial_evaluation.npz')['prediction']
            masks={'distance_1':distance==1,'distance_2':distance==2,'distance_ge3':distance>=3,
                   'A_seen_in_initial_L':np.array([k[:5] in seen for k in hkeys]),'A_unseen_in_initial_L':np.array([k[:5] not in seen for k in hkeys])}
            for a in sorted({k[:5] for k in hkeys}):masks['A_'+a]=np.array([k[:5]==a for k in hkeys])
            for method_path in sorted(path.glob('*/evaluation.npz')):
                method=method_path.parent.name;saved=np.load(method_path);prediction=saved['prediction'];np.testing.assert_array_equal(saved['truth'],y[h])
                selected=saved['selected_indices'];labels=y[selected];initial_best=float(y[l].min());selected_best=float(labels.min())
                discovery.append({'stage':stage,'phase':phase,'seed':seed,'initial_size':size,'method':method,'query_count':len(selected),
                    'selected_best_gbsa':selected_best,'selected_mean_gbsa':float(labels.mean()),'selected_best10_mean_gbsa':float(np.sort(labels)[:10].mean()),
                    'query_pool_discovery_regret':selected_best-float(y[u].min()),'initial_best_gbsa':initial_best,
                    'cumulative_best_gbsa':min(initial_best,selected_best),'improvement_over_initial_best':initial_best-min(initial_best,selected_best),
                    'scope':'secondary old-table replay description; not a method-selection endpoint'})
                for name,mask in masks.items():
                    before=result(y[h][mask],initial[mask]);after=result(y[h][mask],prediction[mask])
                    strata.append({'stage':stage,'phase':phase,'seed':seed,'initial_size':size,'method':method,'stratum':name,'n_test_rows':int(mask.sum()),
                         'initial_spearman':before['spearman'],'final_spearman':after['spearman'],
                         'delta_spearman':None if before['spearman'] is None or after['spearman'] is None else after['spearman']-before['spearman'],
                         'initial_MAE':before['MAE'],'final_MAE':after['MAE'],'initial_RMSE':before['RMSE'],'final_RMSE':after['RMSE'],
                         'definition':'stratum fixed relative to shared initial L; Spearman requires >=20 rows'})
    table(OUT/'auxiliary_strata_per_seed.csv',strata)
    table(OUT/'secondary_discovery_per_seed.csv',discovery)
    counts=[{'stage':stage,'phase':phase,'A':a,'seeds_with_A_in_H':len(value['seeds']),'unique_D0_sequences_in_H':len(value['unique_indices']),
             'test_row_occurrences_across_seeds':value['test_rows_across_seeds'],'independent_sample_count':False} for (stage,phase,a),value in sorted(frequencies.items())]
    table(OUT/'test_A_frequency.csv',counts)
    groups=collections.defaultdict(list)
    for row in strata:groups[row['stage'],row['phase'],row['initial_size'],row['method'],row['stratum']].append(row)
    summary=[]
    for (stage,phase,size,method,name),records in sorted(groups.items()):
        valid=[r for r in records if r['final_spearman'] is not None]
        paired=[r for r in records if r['delta_spearman'] is not None]
        summary.append({'stage':stage,'phase':phase,'initial_size':size,'method':method,'stratum':name,'seeds_with_stratum':sum(r['n_test_rows']>0 for r in records),
             'seeds_with_defined_spearman':len(valid),'mean_final_spearman':None if not valid else float(np.mean([r['final_spearman'] for r in valid])),
             'seeds_with_defined_delta_spearman':len(paired),'mean_delta_spearman':None if not paired else float(np.mean([r['delta_spearman'] for r in paired])),
             'mean_test_rows':float(np.mean([r['n_test_rows'] for r in records]))})
    table(OUT/'auxiliary_strata_summary.csv',summary)
    record={'status':'COMPLETE_SAVED_ARRAY_AUXILIARY_ANALYSIS','stratum_rows':len(strata),'frequency_rows':len(counts),'summary_rows':len(summary),'secondary_discovery_units':len(discovery),
            'new_model_calls':0,'used_for_method_selection':False,'R100_truth_accessed':False,'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu}
    (OUT/'auxiliary_analysis_receipt.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record))

if __name__=='__main__':main()
