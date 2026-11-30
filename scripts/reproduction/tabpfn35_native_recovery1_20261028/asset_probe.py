"""Official fixed-version asset access check without model loading."""
from pathlib import Path
import json,os,time,urllib.request,urllib.error

COMMIT='c70b6ef0488858d32244c52222abfc0c5be207d6'
REVISION='06bf2ba35c80a92a3b9abb436b99cf49e7a0365e'
REPO='Prior-Labs/tabpfn_3_5';WEIGHT='tabpfn-v3.5-20260909.safetensors'

def request(url,method='GET',token=None):
    headers={'User-Agent':'FMN-independent-native-comparison'}
    if token:headers['Authorization']='Bearer '+token
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers=headers,method=method),timeout=45) as r:
            data=r.read() if method=='GET' else b''
            return {'status':r.status,'data':data,'error_code':r.headers.get('X-Error-Code'),'error_message':r.headers.get('X-Error-Message'),'content_length':r.headers.get('Content-Length')}
    except urllib.error.HTTPError as e:
        body=e.read().decode('utf-8','replace')[:1200]
        return {'status':e.code,'error_code':e.headers.get('X-Error-Code'),'error_message':e.headers.get('X-Error-Message'),'body':body}
    except Exception as e:return {'status':None,'network_error':str(e)}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args();start=time.time();token=None
    try:
        from huggingface_hub import get_token
        token=get_token()
    except ImportError:pass
    if not token:token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if not token:
        path=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'token'
        if path.is_file():token=path.read_text().strip()
    result={'started_unix':start,'software_commit':COMMIT,'model_repository':REPO,'model_revision':REVISION,'weight':WEIGHT,'existing_HF_credential_available':bool(token),'new_login_or_license_acceptance_performed':False,'model_calls':0}
    r=request('https://api.github.com/repos/PriorLabs/TabPFN/commits/'+COMMIT)
    if r.get('status')==200:
        v=json.loads(r.pop('data'));r.update(commit=v['sha'],message=v['commit']['message'].splitlines()[0])
    result['official_software_commit']=r
    r=request('https://huggingface.co/api/models/'+REPO+'/revision/'+REVISION+'?blobs=true',token=token)
    if r.get('status')==200:
        v=json.loads(r.pop('data'));r.update(sha=v.get('sha'),gated=v.get('gated'),private=v.get('private'),weight_record=next((s for s in v.get('siblings',[]) if s['rfilename']==WEIGHT),None))
    result['official_model_metadata']=r
    result['weight_access']=request('https://huggingface.co/'+REPO+'/resolve/'+REVISION+'/'+WEIGHT,method='HEAD',token=token)
    result['weight_access'].pop('data',None)
    result['wall_seconds']=time.time()-start;result['finished_unix']=time.time()
    result['status']='ACCESS_AVAILABLE' if result['weight_access']['status']==200 else 'ASSET_ACCESS_NOT_AVAILABLE'
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True))
if __name__=='__main__':main()
