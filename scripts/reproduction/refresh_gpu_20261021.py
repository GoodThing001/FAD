"""New-data-only GPU neural baselines; fixed budgets, train-only normalization."""
from __future__ import annotations
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scripts.reproduction.refresh_benchmark_20261021 import load_data,atomic_json,metrics,digest
from scripts.reproduction.refresh_features_20261021 import combine

class CNN(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Sequential(nn.Conv1d(4,32,7,padding=3),nn.GELU(),nn.Conv1d(32,32,5,padding=2),nn.GELU());self.head=nn.Sequential(nn.Flatten(),nn.Linear(32*149,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,x):return self.head(self.conv(x.transpose(1,2))).squeeze(-1)

def train(X,y,tr,te,seed,kind,members,epochs,ck):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    sc=StandardScaler().fit(X[tr]);a=sc.transform(X[tr]);b=sc.transform(X[te]);mean=y[tr].mean();std=y[tr].std();Y=torch.tensor((y[tr]-mean)/std,dtype=torch.float32,device='cuda')
    if kind=='CNN':a=X[tr].reshape(-1,149,4);b=X[te].reshape(-1,149,4)
    A=torch.tensor(a,dtype=torch.float32,device='cuda');B=torch.tensor(b,dtype=torch.float32,device='cuda');pred=[]
    for m in range(members):
        torch.manual_seed(seed*100+m);torch.cuda.manual_seed_all(seed*100+m)
        net=CNN() if kind=='CNN' else nn.Sequential(nn.Linear(X.shape[1],128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        net=net.cuda();opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
        for epoch in range(epochs):
            net.train();order=torch.randperm(len(tr),device='cuda')
            for ix in order.split(128):
                p=net(A[ix]).reshape(-1);loss=nn.functional.mse_loss(p,Y[ix]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        net.eval()
        with torch.no_grad():pred.append(net(B).reshape(-1).cpu().numpy()*std+mean)
    return np.mean(pred,axis=0),np.std(pred,axis=0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--features',default='');ap.add_argument('--structure',action='store_true');ap.add_argument('--seeds',type=int,default=30);ap.add_argument('--seed-start',type=int,default=21001);ap.add_argument('--members',type=int,default=5);ap.add_argument('--epochs',type=int,default=80);ap.add_argument('--output',required=True);ap.add_argument('--log-dir',required=True);args=ap.parse_args()
    assert torch.cuda.is_available(),'GPU required; no implicit CPU fallback'
    root=Path(__file__).resolve().parents[2];df,blocks,names=load_data(args);y=df.gbsa.to_numpy();out=root/args.output;ck=root/args.log_dir;ck.mkdir(parents=True,exist_ok=True)
    recipes=[('MLP',k) for k in (['N','PKWEN'] if args.structure else ['P','K','W','E','PKWE'])]+([] if args.structure else [('CNN','P')])
    fp=ck/'fingerprint.json';identity={'data':digest(root/args.data),'feature':digest(root/args.features) if args.features else None,'source':digest(__file__),'recipes':recipes,'members':args.members,'epochs':args.epochs,'seeds':list(range(args.seed_start,args.seed_start+args.seeds))}
    identity=json.loads(json.dumps(identity))
    if fp.exists():assert json.loads(fp.read_text())==identity
    else:atomic_json(fp,identity)
    rows=[]
    atomic_json(ck/'gpu_environment.json',{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'cuda':torch.version.cuda,'device':0})
    for seed in identity['seeds']:
        tr,te=train_test_split(np.arange(len(df)),test_size=.2,random_state=seed)
        atomic_json(ck/f'split_{seed}.json',{'train':tr.tolist(),'test':te.tolist()})
        for kind,key in recipes:
            name=f'{seed}_{kind}_{key}';done=ck/(name+'.json');predfile=ck/(name+'.csv')
            if done.exists():
                row=json.loads(done.read_text());assert digest(predfile)==row['prediction_sha256']
            else:
                t=time.time();X,_=combine(blocks,names,key);p,s=train(X,y,tr,te,seed,kind,args.members,args.epochs,ck)
                assert np.isfinite(p).all()
                pd.DataFrame({'canonical_index':te,'truth':y[te],'prediction':p,'ensemble_std':s}).to_csv(predfile,index=False)
                row={'seed':seed,'model':kind,'features':key,'selector':'all','target':'raw','split':'random','members':args.members,'epochs':args.epochs,**metrics(y[te],p),'seconds':time.time()-t,'prediction_file':predfile.name,'prediction_sha256':digest(predfile)};atomic_json(done,row)
            rows.append(row);pd.DataFrame(rows).to_csv(out,index=False)
            print(json.dumps({'seed':seed,'model':kind,'features':key,'spearman':row['spearman'],'rows':len(rows)}),flush=True)
if __name__=='__main__':main()
