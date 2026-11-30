"""Deploy and inspect the separately authorized two-arm finite-pool task."""
from pathlib import Path
import argparse,base64,json,shlex,sys
from sync_remote import connect,_mkdirs
ROOT=Path(__file__).resolve().parents[1];REMOTE='/home/hzeng/project/FAD_REFRESH_20261021';TAG='tabpfn35_vs_tabicl_greedy_20261029'
PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['command','deploy','posttools','fetch']);ap.add_argument('--file');a=ap.parse_args();client=connect()
    try:
        if a.mode=='command':
            code=Path(a.file).read_text(encoding='utf-8-sig');encoded=base64.b64encode(code.encode()).decode();command=PY+' -B -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(encoded)+'))')
            _,out,err=client.exec_command(command,timeout=60);print(out.read().decode('utf-8','replace'));print(err.read().decode('utf-8','replace'));raise SystemExit(out.channel.recv_exit_status())
        s=client.open_sftp()
        if a.mode=='posttools':
            for name in ['tabpfn35_greedy_postprocess_20261029.py','tabpfn35_greedy_package_20261029.py']:
                s.put(str(ROOT/'tools'/name),REMOTE+'/tools/'+name)
            s.close();print('Saved-record export tools synchronized; executing source and configuration untouched.');return
        if a.mode=='fetch':
            import time,shutil
            dest=ROOT/'evidence'/TAG/'delivery';dest.mkdir(parents=True,exist_ok=True)
            remote='/tmp/'+TAG+'_delivery.tar.gz'
            receipt=json.loads(s.open(REMOTE+'/reports/'+TAG+'/archive_preparation_receipt.json').read());assert receipt['status']=='COMPLETE_ARCHIVE'
            archive_folder=dest if shutil.disk_usage(dest).free>=receipt['archive_bytes']+2*2**30 else Path('C:/Users/mmc/.codex/visualizations/2026/10/21/01a15c07-d5f9-7d43-aadb-cb836c379edb')/'research_archives'/TAG
            archive_folder.mkdir(parents=True,exist_ok=True);assert shutil.disk_usage(archive_folder).free>=receipt['archive_bytes']+2*2**30
            local=archive_folder/(TAG+'_delivery.tar.gz');assert not local.exists()
            started=time.time();cpu=time.process_time();s.get(remote,str(local));assert local.stat().st_size==receipt['archive_bytes']
            value={'status':'COMPLETE_TRANSFER','started_unix':started,'finished_unix':time.time(),'transfer_wall_seconds':time.time()-started,'local_self_CPU_seconds':time.process_time()-cpu,'bytes':local.stat().st_size,'archive':str(local),'remote_archive_receipt':receipt,'model_calls_added':0}
            (dest/'transfer_receipt.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');s.close();print(json.dumps(value));return
        for folder in ['scripts/reproduction/'+TAG,'configs/experiments/'+TAG]:
            for path in (ROOT/folder).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    dest=REMOTE+'/'+path.relative_to(ROOT).as_posix();_mkdirs(s,dest.rsplit('/',1)[0]);s.put(str(path),dest)
        for name in ['synthetic_inputs.npz','data_identity.json','seed_occupancy.json','preparation_receipt.json','command_validation/budget_contract.json']:
            path=ROOT/'reports'/TAG/name
            if path.exists():
                dest=REMOTE+'/'+path.relative_to(ROOT).as_posix();_mkdirs(s,dest.rsplit('/',1)[0]);s.put(str(path),dest)
        s.close();print('Independent execution files synchronized; no model calls.')
    finally:client.close()
if __name__=='__main__':main()
