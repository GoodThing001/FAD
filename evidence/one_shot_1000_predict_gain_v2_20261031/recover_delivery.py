"""Recover the immutable completed payload with bounded SFTP read requests."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import shutil
import sys
import tarfile
import time
import paramiko

ROOT=Path(__file__).resolve().parents[2]
TAG='one_shot_1000_predict_gain_v2_20261031'
HERE=Path(__file__).resolve().parent
REMOTE='/home/hzeng/project/FAD_ONE_SHOT_1000_PREDICT_GAIN_V2_20261031'
PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
sys.path.insert(0,str(ROOT/'tools'))
from sync_remote import connect

def save(name,value):
    temporary=HERE/(name+'.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temporary.replace(HERE/name)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['pack','fetch','extract']);args=parser.parse_args()
    if args.mode=='extract':
        start=time.time();cpu=time.process_time()
        inventory=json.loads((HERE/'recovery_inventory.json').read_text(encoding='utf-8'))
        archive=HERE/'delivery.tar.gz';assert archive.stat().st_size==inventory['archive_bytes']
        recovered=HERE/'recovered';recovered.mkdir(exist_ok=False)
        with tarfile.open(archive) as source:
            for member in source:
                target=(recovered/member.name).resolve();assert target.is_relative_to(recovered.resolve()) and member.isfile()
                source.extract(member,recovered)
        for row in inventory['files']:assert (recovered/row['path']).stat().st_size==row['bytes']
        save('recovery_receipt.json',{'status':'COMPLETE_RECOVERED_PAYLOAD','files':len(inventory['files']),
             'source_bytes':inventory['source_bytes'],'archive_bytes':inventory['archive_bytes'],'derived_remote_only':inventory['derived_remote_only'],
             'raw_model_arrays_complete':True,'new_model_calls':0,'recovered_directory':str(recovered)})
        save('archive_extraction_costs.json',{'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu,'scope':'local extraction and complete inventory-size verification'})
        print(json.dumps({'status':'COMPLETE_RECOVERED_PAYLOAD','files':len(inventory['files'])}));return
    client=connect()
    try:
        if args.mode=='pack':
            code="""from pathlib import Path
import json,tarfile,time
r=Path(REMOTE);tag=TAG;o=r/'reports'/tag
assert (o/'complete_process_tree_costs.json').exists() or (o/'SUPERVISOR_FAILED.json').exists(),'process_tree_not_terminal'
archive=r/(tag+'_complete_payload.tar.gz');assert not archive.exists(),'payload_already_created'
groups=['reports/'+tag,'configs/experiments/'+tag,'scripts/reproduction/'+tag,'evidence/'+tag,'runs/'+tag,'runs/'+tag+'_development','runs/'+tag+'_confirmation']
files=[];derived=[]
for group in groups:
 for file in (r/group).rglob('*'):
  if not file.is_file() or file.suffix=='.pyc':continue
  record={'path':file.relative_to(r).as_posix(),'bytes':file.stat().st_size}
  if file.suffix=='.uint8':derived.append(record)
  else:files.append(record)
started=time.time();cpu=time.process_time()
with tarfile.open(archive,'w:gz',compresslevel=1) as target:
 for record in files:target.add(r/record['path'],arcname=record['path'],recursive=False)
inventory={'archive':str(archive),'archive_bytes':archive.stat().st_size,'files':files,'source_bytes':sum(v['bytes'] for v in files),'derived_remote_only':derived,'packing_wall_seconds':time.time()-started,'packing_CPU_seconds':time.process_time()-cpu}
path=r/(tag+'_complete_payload_inventory.json');path.write_text(json.dumps(inventory,indent=2));print(json.dumps({'inventory_path':str(path),'archive_bytes':inventory['archive_bytes'],'source_bytes':inventory['source_bytes'],'files':len(files)}))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            encoded=base64.b64encode(code.encode()).decode()
            _,stdout,stderr=client.exec_command(PY+' -B -c '+shlex.quote("import base64;exec(base64.b64decode('"+encoded+"'))"),timeout=1800)
            output=stdout.read().decode();error=stderr.read().decode();assert stdout.channel.recv_exit_status()==0,(output,error)
            summary=json.loads(output);sftp=client.open_sftp();sftp.get(summary['inventory_path'],str(HERE/'recovery_inventory.json'));sftp.close()
            print(json.dumps(summary));return
        inventory=json.loads((HERE/'recovery_inventory.json').read_text(encoding='utf-8'));expected=inventory['archive_bytes']
        destination=HERE/'delivery.tar.gz';partial=HERE/'delivery.tar.gz.part'
        assert not destination.exists();offset=partial.stat().st_size if partial.exists() else 0
        assert shutil.disk_usage(ROOT).free>expected-offset+inventory['source_bytes']+512*2**20,'local_disk_capacity'
        sftp=paramiko.SFTPClient.from_transport(client.get_transport(),window_size=64*2**20);sftp.get_channel().settimeout(180)
        try:
            assert sftp.stat(inventory['archive']).st_size==expected
            start=time.time();cpu=time.process_time()
            with sftp.open(inventory['archive'],'rb') as source,partial.open('ab' if offset else 'xb') as target:
                for position in range(offset,expected,64*32768):
                    chunks=[(p,min(32768,expected-p)) for p in range(position,min(position+64*32768,expected),32768)]
                    for (_,length),block in zip(chunks,source.readv(chunks)):
                        assert len(block)==length;target.write(block)
                    target.flush()
                    save('recovery_progress.json',{'status':'FETCHING','received_bytes':target.tell(),'archive_bytes':expected,'elapsed_seconds':time.time()-start,'new_model_calls':0})
            assert partial.stat().st_size==expected;partial.replace(destination)
            save('archive_transfer_costs.json',{'wall_seconds':time.time()-start,'bytes':expected,'initial_resumed_bytes':offset,
                 'CPU_seconds':time.process_time()-cpu,'scope':'local bounded SFTP archive transfer after connection setup; includes reader and writer threads','new_model_calls':0})
            print(json.dumps({'archive':str(destination),'bytes':expected}))
        finally:sftp.close()
    finally:client.close()

if __name__=='__main__':main()
