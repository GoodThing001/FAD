"""Download only the authorized official pinned source and Base asset."""
from pathlib import Path
import urllib.request,zipfile,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1];TAG='tabpfn35_native_20261028';BASE=ROOT/'external'/TAG
COMMIT='c70b6ef0488858d32244c52222abfc0c5be207d6';REV='06bf2ba35c80a92a3b9abb436b99cf49e7a0365e'

def fetch(url,dest):
    assert not dest.exists();start=time.time();cpu=time.process_time();received=0
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'FMN-independent-native-comparison'}),timeout=60) as r,dest.open('xb') as out:
        while True:
            data=r.read(4*2**20)
            if not data:break
            out.write(data);received+=len(data)
    return {'URL':url,'path':str(dest.relative_to(ROOT)),'bytes':received,'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('asset',choices=['source','weight']);a=ap.parse_args();BASE.mkdir(exist_ok=True)
    if a.asset=='source':
        dest=BASE/('TabPFN-'+COMMIT+'.zip');record=fetch('https://codeload.github.com/PriorLabs/TabPFN/zip/'+COMMIT,dest)
        with zipfile.ZipFile(dest) as z:
            roots={n.split('/')[0] for n in z.namelist()};assert roots=={'TabPFN-'+COMMIT};z.extractall(BASE)
        record.update(source_commit=COMMIT,source_folder=str((BASE/('TabPFN-'+COMMIT)).relative_to(ROOT)))
    else:
        dest=BASE/'tabpfn-v3.5-20260909.safetensors';record=fetch('https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/'+REV+'/'+dest.name,dest)
        digest=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest();assert record['bytes']==876027932 and digest=='ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3'
        record.update(model_revision=REV,asset_sha256=digest,asset_identity='PASS_PINNED_BASE_ASSET',model_calls=0,authentication_required_by_endpoint=False)
    (ROOT/'reports'/TAG/('asset_'+a.asset+'_receipt.json')).write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');print(json.dumps(record))
if __name__=='__main__':main()
