"""Recover the finished reduced-scope package without executing scientific code."""
from pathlib import Path
import argparse,json,shlex,sys,time
from sync_remote import connect
ROOT=Path(__file__).resolve().parents[1];TAG='rna_round16_24h_r1_20261027'
REMOTE='/home/hzeng/project/FAD_REFRESH_20261021'
DEST=ROOT/'evidence'/TAG/'delivery_20261027'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--full',action='store_true');a=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True);start=time.time();client=connect();sftp=client.open_sftp()
    try:
        code="""from pathlib import Path
import json
r=Path(ROOT_LITERAL);tag=TAG_LITERAL
report=json.loads((r/'reports'/tag/'report_artifact.json').read_text())['path']
roots=['reports/'+tag,'runs/'+tag+'_execution','configs/experiments/'+tag,'scripts/reproduction/'+tag,report]
out=[]
for name in roots:
 p=r/name
 for f in ([p] if p.is_file() else p.rglob('*')):
  if f.is_file() and '__pycache__' not in f.parts and not f.name.endswith('.pyc'):
   out.append({'path':f.relative_to(r).as_posix(),'bytes':f.stat().st_size})
print(json.dumps(out))
""".replace('ROOT_LITERAL',repr(REMOTE)).replace('TAG_LITERAL',repr(TAG))
        _,stdout,stderr=client.exec_command('/usr/bin/python3 -c '+shlex.quote(code),timeout=60)
        inventory=json.loads(stdout.read().decode());assert stdout.channel.recv_exit_status()==0,stderr.read().decode()
        manifest=DEST/'remote_file_inventory.json'
        if not manifest.exists():manifest.write_text(json.dumps(inventory,indent=2),encoding='utf-8')
        else:assert json.loads(manifest.read_text())==inventory,'finished_package_changed'
        def small(item):
            path=item['path'];parts=Path(path).parts
            if path.startswith(('docs/','configs/','scripts/','runs/')):return True
            if len(parts)==3:return True
            if path.endswith(('predictions.sqlite','split.json','call_ledger.json','COMPLETE_FIXED.json','feature_selection.json','complete.json','summary.json','trace.json','indices.json','optimizer_inventory.json')):return True
            if '/post_replay/' in path and len(parts)==4:return True
            return '/plots/' in path or '/post_resources/' in path or (path.endswith(('.json','.csv','.log')) and '/states/' not in path)
        selected=inventory if a.full else [item for item in inventory if small(item)]
        completed=0;done_bytes=0;skipped=0;phase='full' if a.full else 'delivery'
        for item in selected:
            local=DEST/item['path'];local.parent.mkdir(parents=True,exist_ok=True)
            if local.exists():
                assert local.stat().st_size==item['bytes'],'existing_recovery_size_diff';skipped+=1
            else:
                temporary=local.with_name(local.name+'.part');sftp.get(REMOTE+'/'+item['path'],str(temporary))
                assert temporary.stat().st_size==item['bytes'];temporary.replace(local)
            completed+=1;done_bytes+=item['bytes']
            progress={'phase':phase,'status':'RECOVERING','started_unix':start,'time_unix':time.time(),'completed_files':completed,'selected_files':len(selected),'verified_size_bytes':done_bytes,'total_selected_bytes':sum(x['bytes'] for x in selected),'skipped_existing_files':skipped,'last_file':item['path'],'model_calls':0}
            (DEST/(phase+'_recovery.json')).write_text(json.dumps(progress,indent=2),encoding='utf-8')
        progress.update(status='COMPLETE_RECOVERY',elapsed_seconds=time.time()-start)
        (DEST/(phase+'_recovery.json')).write_text(json.dumps(progress,indent=2),encoding='utf-8');print(json.dumps(progress))
        if not a.full:
            source=next(x['path'] for x in inventory if x['path'].startswith('docs/'))
            target=ROOT/source;assert not target.exists(),'local_report_already_exists'
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((DEST/source).read_bytes())
            for item in selected:
                if item['path'].startswith('reports/'+TAG+'/') and '/development/' not in item['path']:
                    target=ROOT/item['path']
                    if target.exists():
                        if target.read_bytes()==(DEST/item['path']).read_bytes():continue
                        # Existing local previews remain separate from the recovered final package.
                        continue
                    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((DEST/item['path']).read_bytes())
    finally:sftp.close();client.close()


if __name__=='__main__':main()
