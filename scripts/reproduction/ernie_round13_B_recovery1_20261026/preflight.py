"""Read-only active-data, formal seed occupancy and shared-resource admission."""
from pathlib import Path
import csv,hashlib,json,os,subprocess,time
ROOT=Path(__file__).resolve().parents[3]
TARGET=set(range(141001,141031))|set(range(143001,143031))
def seed_numbers(value,key=''):
    found=set()
    if isinstance(value,dict):
        for k,v in value.items():found|=seed_numbers(v,k)
        for k,v in value.items():
            if k.replace('-','_') in ('seed_start','start_seed') and isinstance(v,int):
                n=value.get('seeds',value.get('count',1))
                if isinstance(n,int):found.update(range(v,v+n))
    elif isinstance(value,list):
        for x in value:found|=seed_numbers(x,key)
    elif isinstance(value,int) and 'seed' in key.lower():found.add(value)
    return found

def main():
    import psutil
    active=json.loads((ROOT/'data/active_dataset.json').read_text())
    row=next(x for x in csv.DictReader((ROOT/'data/registry.csv').open()) if x['dataset_id']==active['dataset_id'])
    digest=hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest()
    assert active['dataset_id']=='fad_latest_20261021' and digest==row['sha256'].lower()==active['sha256'].lower()
    occupied=[];examined=0;draft=[]
    for folder,pattern in [('runs','*/config.json'),('configs/experiments','**/*.json')]:
        for p in (ROOT/folder).glob(pattern):
            if 'structure_features_round13_20261026_' in p.as_posix() or 'ernie_round13_B_recovery1_20261026' in p.as_posix():continue
            try:d=json.loads(p.read_text(encoding='utf-8'))
            except (ValueError,UnicodeError):continue
            hit=sorted(seed_numbers(d)&TARGET)
            if not hit:continue
            if isinstance(d,dict) and str(d.get('status','')).startswith('DRAFT'):draft.append(str(p.relative_to(ROOT)));continue
            examined+=1;occupied.append({'path':str(p.relative_to(ROOT)),'seeds':hit})
    result={'status':'ADMITTED' if not occupied else 'STOP_SEEDS_OCCUPIED','at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'data_identity':{'id':active['dataset_id'],'sha256':digest},'occupied':occupied,'drafts_ignored':draft,'logical_cpus':os.cpu_count(),'load':os.getloadavg(),'available_ram_gib':psutil.virtual_memory().available/2**30,'free_disk_gib':psutil.disk_usage(ROOT).free/2**30,'gpu_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'compute_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True),'project_runs':[]}
    for p in psutil.process_iter(['cmdline']):
        c=p.info['cmdline'] or []
        if any(x.endswith('run_experiment.py') for x in c):result['project_runs'].append({'pid':p.pid,'command':c})
    out=ROOT/'reports/ernie_round13_B_recovery1_20261026';out.mkdir(parents=True,exist_ok=True)
    (out/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if occupied:raise SystemExit(2)
    if result['available_ram_gib']<16 or result['free_disk_gib']<8 or result['project_runs']:raise RuntimeError('insufficient_shared_resources')
    first=result['gpu_csv'].splitlines()[0].rsplit(',',2)
    if float(first[1])<8192:raise RuntimeError('GPU0_memory_reservation_not_available')
if __name__=='__main__':main()
