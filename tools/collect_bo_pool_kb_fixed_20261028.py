"""Recover the terminal replacement run as one immutable saved-record archive."""
from pathlib import Path
import json,time,tarfile
from sync_remote import connect
ROOT=Path(__file__).resolve().parents[1];TAG='bo_pool_kb_fixed_20261028'
REMOTE='/home/hzeng/project/FAD_REFRESH_20261021'

def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    target=ROOT/'evidence'/TAG;target.mkdir(parents=True,exist_ok=True)
    archive=target/'saved_records_20261028.tar.gz';dest=target/'remote_archive_delivery_20261028'
    assert not archive.exists() and not dest.exists(),'preserve existing recovery'
    client=connect();start=time.time();last=0
    try:
        s=client.open_sftp();remote=REMOTE+'/reports/'+TAG+'_saved_records.tar.gz';size=s.stat(remote).st_size
        def progress(done,total):
            nonlocal last
            if done-last>=64*2**20 or done==total:
                last=done;write(target/'collection_progress.json',{'received_bytes':done,'total_bytes':total,'time_unix':time.time(),'model_calls':0})
        s.get(remote,str(archive),callback=progress);s.close();assert archive.stat().st_size==size
    finally:client.close()
    transfer=time.time()-start;dest.mkdir()
    with tarfile.open(archive,'r:gz') as tf:
        members=tf.getmembers();tf.extractall(dest,filter='data')
    files=[m for m in members if m.isfile()]
    assert all((dest/m.name).stat().st_size==m.size for m in files)
    write(target/'collection_receipt.json',{'status':'RECOVERED_TERMINAL_SAVED_RECORDS','remote_archive':remote,'archive_bytes':size,'files':len(files),'expanded_bytes':sum(m.size for m in files),'transfer_wall_seconds':transfer,'complete_recovery_wall_seconds':time.time()-start,'additional_model_calls':0,'destination':str(dest)})
    print(json.dumps({'destination':str(dest),'files':len(files),'archive_bytes':size}))
if __name__=='__main__':main()
