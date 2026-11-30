"""Independent fixed TabPFN3.5 preparation through the existing SSH connection."""
from pathlib import Path
import sys,json,shlex,argparse,base64,time
from sync_remote import connect,_mkdirs
ROOT=Path(__file__).resolve().parents[1];REMOTE='/home/hzeng/project/FAD_REFRESH_20261021';PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python';TAG='tabpfn35_native_recovery2_20261028'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['inventory','asset_probe','deploy','command','upload_assets','collect','fetch']);ap.add_argument('--file');a=ap.parse_args();client=connect()
    try:
        if a.mode=='command':
            code=Path(a.file).read_text(encoding='utf-8-sig');encoded=base64.b64encode(code.encode('utf-8')).decode('ascii')
            command=PY+' -B -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(encoded)+'))')
            _,out,err=client.exec_command(command,timeout=300);stdout=out.read().decode('utf-8','replace');stderr=err.read().decode('utf-8','replace');status=out.channel.recv_exit_status()
            print(stdout);print(stderr);raise SystemExit(status)
        if a.mode=='collect':
            command='cd '+REMOTE+' && tar -czf /tmp/tabpfn35_native_recovery2_20261028_delivery.tar.gz reports/'+TAG+' configs/experiments/'+TAG+' scripts/reproduction/'+TAG+' scripts/reproduction/tabpfn35_record_validation_20261028 runs/'+TAG+'_execution docs/汇报/独立TabPFN35原生回归与TabICL对照报告_20261028_续跑2.md'
            _,out,err=client.exec_command(command,timeout=180);stdout=out.read();stderr=err.read();status=out.channel.recv_exit_status();assert status==0,stderr.decode('utf-8','replace')
            destination=ROOT/'evidence'/TAG/'delivery_20261028';destination.mkdir(parents=True,exist_ok=False);s=client.open_sftp();s.get('/tmp/tabpfn35_native_recovery2_20261028_delivery.tar.gz',str(destination/'remote_delivery.tar.gz'));s.close();print(str(destination));return
        if a.mode=='fetch':
            code="import psutil,json;print(json.dumps({'active_archive_processes':[p.pid for p in psutil.process_iter(['name','status']) if p.pid in [1768938,1768940] and p.info['status']!='zombie']}))"
            _,out,err=client.exec_command(PY+' -B -c '+shlex.quote(code),timeout=30);status=json.loads(out.read());assert not status['active_archive_processes'],status
            start=time.time();destination=ROOT/'evidence'/TAG/'delivery_20261028';destination.mkdir(parents=True,exist_ok=False);s=client.open_sftp();source='/tmp/tabpfn35_native_recovery2_20261028_delivery.tar.gz';size=s.stat(source).st_size;s.get(source,str(destination/'remote_delivery.tar.gz'));assert (destination/'remote_delivery.tar.gz').stat().st_size==size;s.close()
            (destination/'transfer_receipt.json').write_text(json.dumps({'started_unix':start,'finished_unix':time.time(),'transfer_wall_seconds':time.time()-start,'bytes':size,'archive_reused_without_recompression':True,'additional_model_calls':0},indent=2)+'\n',encoding='utf-8');print(str(destination));return
        if a.mode=='upload_assets':
            s=client.open_sftp();base=ROOT/'external'/TAG;files=[base/'TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6.zip',base/'tabpfn-v3.5-20260909.safetensors',*list((base/'wheels').glob('*.whl'))]
            for f in files:
                dest=REMOTE+'/'+f.relative_to(ROOT).as_posix();_mkdirs(s,dest.rsplit('/',1)[0])
                try:info=s.stat(dest)
                except FileNotFoundError:info=None
                if info:assert info.st_size==f.stat().st_size,'existing asset size mismatch'
                else:s.put(str(f),dest)
            s.close();print('uploaded pinned official source archive and one Base checkpoint');return
        if a.mode=='deploy':
            s=client.open_sftp()
            for folder in ['scripts/reproduction/'+TAG,'configs/experiments/'+TAG,'scripts/reproduction/tabpfn35_record_validation_20261028']:
                for f in (ROOT/folder).rglob('*'):
                    if f.is_file() and '__pycache__' not in f.parts:
                        dest=REMOTE+'/'+f.relative_to(ROOT).as_posix();_mkdirs(s,dest.rsplit('/',1)[0]);s.put(str(f),dest)
            _mkdirs(s,REMOTE+'/reports/'+TAG)
            for name in ['synthetic_inputs.npz','no_model_contract_checks.json','asset_source_receipt.json','asset_weight_receipt.json','asset_access_local.json','budget_dry_run.json','scientific_identity_review.json','takeover_time_record.json']:
                f=ROOT/'reports'/TAG/name
                if f.exists():s.put(str(f),REMOTE+'/reports/'+TAG+'/'+name)
            dest=REMOTE+'/reports/'+TAG+'/call_ledger.json'
            try:s.stat(dest)
            except FileNotFoundError:s.put(str(ROOT/'reports'/TAG/'call_ledger.json'),dest)
            s.close();print('deployed independent preparation files; existing ledger preserved');return
        if a.mode=='asset_probe':command='cd '+REMOTE+' && '+PY+' -B -m scripts.reproduction.'+TAG+'.asset_probe --output reports/'+TAG+'/asset_access.json'
        else:
            code="""from pathlib import Path
import subprocess,json,time,psutil
root=Path(ROOT_VALUE);tag=TAG_VALUE
v={'time_unix':time.time(),'GPU_csv':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'GPU_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True),'RAM_available_GiB':psutil.virtual_memory().available/2**30,'free_disk_GiB':psutil.disk_usage(root).free/2**30,'existing_runs':[p.name for p in (root/'runs').glob(tag+'*')],'existing_weight_candidates':[str(p.relative_to(root)) for p in (root/'external').glob('**/tabpfn-v3.5-20260909.safetensors')],'model_calls':0}
print(json.dumps(v))
""".replace('ROOT_VALUE',repr(REMOTE)).replace('TAG_VALUE',repr(TAG))
            command=PY+' -B -c '+shlex.quote(code)
        _,out,err=client.exec_command(command,timeout=180);stdout=out.read().decode('utf-8','replace');stderr=err.read().decode('utf-8','replace');status=out.channel.recv_exit_status()
        print(stdout);print(stderr)
        if status==0:
            dest=ROOT/'reports'/TAG/('server_inventory.json' if a.mode=='inventory' else 'asset_access_server.json');assert not dest.exists(),'preserve preparation receipt'
            dest.write_text(json.dumps(json.loads(stdout.strip().splitlines()[-1]),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise SystemExit(status)
    finally:client.close()
if __name__=='__main__':main()
