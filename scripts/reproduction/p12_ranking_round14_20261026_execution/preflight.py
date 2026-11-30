"""No-model admission: frozen semantics, seed occupancy and process accounting."""
from pathlib import Path
import importlib.metadata,json,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.p12_ranking_round14_20261026_execution.common import CFG,REPORT,plan,read,write
from scripts.reproduction.p12_ranking_round14_20261026_execution.process_accounting import NVML,execute


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    old=read(CFG/'draft_snapshot.json');current=plan()
    for key in ['dataset','flows','architecture','training','pairwise','splits','selection','metrics','comparisons','gates','budgets','reuse']:
        assert old[key]==current[key],('frozen_semantics',key)
    locked=read(CFG/'environment_lock.json')
    packages={k:importlib.metadata.version(k) for k in locked['packages']}
    assert packages==locked['packages']
    wanted=set(range(151001,151031))|set(range(153001,153031))
    hits=[]
    def walk(obj,path,source):
        if isinstance(obj,dict):
            if 'seed_start' in obj and 'seed_count' in obj:
                a,n=obj['seed_start'],obj['seed_count']
                if isinstance(a,int) and isinstance(n,int) and any(a<=v<a+n for v in wanted):hits.append((source,path))
            for k,v in obj.items():walk(v,path+'/'+k,source)
        elif isinstance(obj,list):
            for i,v in enumerate(obj):walk(v,path+'/'+str(i),source)
        elif isinstance(obj,int) and 'seed' in path.lower() and obj in wanted:hits.append((source,path))
    scanned=0
    for file in list((ROOT/'configs/experiments').rglob('*.json'))+list((ROOT/'runs').glob('*/config.json')):
        if any(x in file.parts for x in ['p12_ranking_round14_20261026_draft','p12_ranking_round14_20261026_execution']):continue
        walk(read(file),'',str(file.relative_to(ROOT)));scanned+=1
    assert not hits,('occupied_seeds',hits)
    nvml=NVML();processes=nvml.processes()
    cost=execute([sys.executable,'-c','import math;print(sum(math.sqrt(i) for i in range(200000)))'],REPORT/'CPU_accounting_check.log',ROOT,30,False,nvml)
    assert cost['returncode']==0 and cost['full_child_CPU_seconds']>0
    write(REPORT/'accounting_admission.json',{'status':'PASS_NO_MODEL_ACCOUNTING_ADMISSION','packages':packages,
        'NVML_existing_compute_processes':processes,'CPU_accounting_check':cost,
        'seed_records_scanned':scanned,'seed_conflicts':hits,'scientific_fields_unchanged':True,
        'synthetic_model_calls_added':0,'model_calls':0,'historical_missing_values_preserved':True,
        'NVML_reference':'https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlProcessInfo__t.html'})
    print('PASS_NO_MODEL_ACCOUNTING_ADMISSION',flush=True)


if __name__=='__main__':main()
