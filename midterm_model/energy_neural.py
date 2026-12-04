"""Gain-aware neural energy experts, using training-only validation."""
import os
os.environ['OMP_NUM_THREADS']='4'
import copy,time,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from train_experiments import seed_all
torch.set_num_threads(4)

class GainExpert(nn.Module):
    def __init__(self,mean,scale,gain,hidden=(32,16)):
        super().__init__()
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(scale,dtype=torch.float32))
        self.register_buffer('gain',torch.tensor(gain,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(len(mean),hidden[0]),nn.SiLU(),nn.Linear(hidden[0],hidden[1]),nn.SiLU(),nn.Linear(hidden[1],1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f,amp):
        return amp*(self.gain+.05*self.net((f-self.mean)/self.scale).squeeze(-1))

def train_expert(f,amp,e,a,b,cols,name,epochs=300,hidden=(32,16)):
    seed_all(291)
    scaler=StandardScaler().fit(f[a][:,cols]);g=np.median(e[a]/amp[a])
    net=GainExpert(scaler.mean_,scaler.scale_,g,hidden)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    tr=torch.tensor(f[a][:,cols]);va=torch.tensor(f[b][:,cols]);at=torch.tensor(amp[a]);av=torch.tensor(amp[b]);target=torch.tensor(e[a],dtype=torch.float32)
    best=float('inf');history=[];bad=0;start=time.time()
    for epoch in range(epochs):
        net.train();total=0
        for ix in torch.randperm(len(a)).split(256):
            opt.zero_grad(set_to_none=True);p=net(tr[ix],at[ix]);loss=((p-target[ix])/1000).square().mean();loss.backward();opt.step();total+=loss.item()*len(ix)
        net.eval()
        with torch.no_grad():p=net(va,av).numpy()
        rmse=mean_squared_error(e[b],p)**.5
        history.append({'epoch':epoch+1,'train_loss':total/len(a),'validation_rmse':rmse})
        if rmse<best:
            best=rmse;state=copy.deepcopy(net.state_dict());best_epoch=epoch+1;bad=0
        else:bad+=1
        if (epoch+1)%50==0:print(name,'epoch',epoch+1,'rmse',rmse,'best',best,flush=True)
        if bad>=70:break
    net.load_state_dict(state);net.eval()
    config={'name':name,'columns':cols.tolist(),'hidden':list(hidden),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'gain':float(g),'epoch':best_epoch,'validation_rmse':best,'history':history,'seconds':time.time()-start}
    torch.save({'state_dict':state,'config':config},f'checkpoints/{name}.pt')
    with torch.no_grad():p=net(torch.tensor(f[:,cols]),torch.tensor(amp)).numpy()
    np.save(f'checkpoints/{name}_all_train_predictions.npy',p)
    print('FINISHED',name,best,best_epoch,flush=True)
    return config,p

if __name__=='__main__':
    d=np.load('tmp/train_features_v2.npz');f=d['features'];amp=d['amp'];e=np.load('train_energy.npy');sp=np.load('initial_split.npz');a,b=sp['train'],sp['validation'];low=e/amp>1
    records=[]
    for name,cols in [('noise',np.r_[0:7,338:354]),('tail',np.r_[0:16,270:323,338:354])]:
        rec,p=train_expert(f,amp,e,a[~low[a]],b[~low[b]],cols,'energy_expert_'+name)
        records.append(rec)
    Path('results/energy_neural.json').write_text(json.dumps(records,indent=2))
