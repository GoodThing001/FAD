from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
def read(p): return pd.read_csv(ROOT/p)
def js(p): return json.loads((ROOT/p).read_text(encoding='utf-8'))
new=read('data/latest_20261021/dataset.csv')
old=read('data/archive/retired_20261021/proxy2000_v2/fad_proxy2000_v2_full.csv')
data={'reference':js('data/latest_20261021/reference.json'),
 'tree':js('reports/dataset_refresh_20261021/final_20261024/main_confirmation_and_motif.json'),
 'stages':read('docs/汇报/新数据集完整汇总_20261027/brief_tables/01_三个阶段代表结果.csv').to_dict('records'),
 'rnafm':read('reports/rnafm_round9_20261025/development_mean_metrics.csv').to_dict('records'),
 'tab10':read('reports/tabicl_round10_20261025/execution/summary.csv').to_dict('records'),
 'learning':read('reports/tabicl_label_coverage_20261027/learning_curve_summary.csv').to_dict('records'),
 'frequency':read('docs/汇报/新数据集完整汇总_20261027/tables/23_25个变化坐标逐碱基计数.csv').to_dict('records'),
 'replay6':read('reports/surrogate_round6_20261024/confirmation_discovery_curve.csv').to_dict('records'),
 'replay7':read('reports/surrogate_round7_20261024/development_discovery_curve.csv').to_dict('records')}
a=read('reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv')
data['adaptation']=a.groupby(['phase','unit'])[['spearman','top10_recall','best10_regret']].mean().reset_index().to_dict('records')
data['distributions']={}
for field,width in [('gbsa',5),('dock',.5)]:
 lo=np.floor(min(new[field].min(),old[field].min())/width)*width
 hi=np.ceil(max(new[field].max(),old[field].max())/width)*width
 bins=np.arange(lo,hi+width,width)
 vals={}
 for label,frame in [('旧141 nt',old),('新149 nt',new)]:
  counts,_=np.histogram(frame[field],bins=bins)
  vals[label]={'density':(counts/len(frame)/width).tolist(),'mean':float(frame[field].mean()),'median':float(frame[field].median()),'std':float(frame[field].std())}
 data['distributions'][field]={'centers':((bins[:-1]+bins[1:])/2).tolist(),'values':vals}
def clean(v):
 if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
 if isinstance(v,list): return [clean(x) for x in v]
 if isinstance(v,float) and not np.isfinite(v): return None
 return v
(OUT/'data.json').write_text(json.dumps(clean(data),ensure_ascii=False,allow_nan=False),encoding='utf-8')
print(json.dumps({'new':len(new),'old':len(old),'distribution_stats':{k:{label:{stat:v for stat,v in values.items() if stat!='density'} for label,values in value['values'].items()} for k,value in data['distributions'].items()}},ensure_ascii=False))
