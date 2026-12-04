"""Reproducible PyTorch experiments on the released training set only."""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import copy, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
threadpool_limits(4)
torch.set_num_threads(4)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

class FeatureNetwork(nn.Module):
    def __init__(self, mean, scale, hidden=(128,64), dropout=.1, regression=False, skip=None):
        super().__init__()
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor(scale,dtype=torch.float32))
        self.regression=regression
        layers=[]; n=len(mean)
        for h in hidden:
            layers += [nn.Linear(n,h), nn.SiLU(), nn.Dropout(dropout)]; n=h
        layers += [nn.Linear(n,1)]
        self.net=nn.Sequential(*layers)
        if regression:
            self.skip=nn.Linear(len(mean),1)
            if skip is not None:
                self.skip.weight.data.copy_(torch.tensor(skip[0],dtype=torch.float32).view(1,-1))
                self.skip.bias.data.fill_(float(skip[1]))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        z=(x-self.mean)/self.scale
        out=self.net(z).squeeze(-1)
        if self.regression: out=out+self.skip(z).squeeze(-1)
        return out

def fit_one(f,y,a,b,task,hidden,dropout,lr,weight_decay,seed=291,max_epochs=180,patience=30,name='model'):
    seed_all(seed)
    scaler=StandardScaler().fit(f[a])
    target=y/1000 if task=='regression' else y.astype(float)
    skip=None
    if task=='regression':
        ridge=Ridge(alpha=100).fit(scaler.transform(f[a]),target[a]); skip=(ridge.coef_,ridge.intercept_)
    net=FeatureNetwork(scaler.mean_,scaler.scale_,hidden,dropout,task=='regression',skip).to(DEVICE)
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=weight_decay)
    criterion=nn.MSELoss() if task=='regression' else nn.BCEWithLogitsLoss()
    xt=torch.tensor(f[a],device=DEVICE); xv=torch.tensor(f[b],device=DEVICE)
    yt=torch.tensor(target[a],dtype=torch.float32,device=DEVICE)
    best=float('inf'); state=None; history=[]; start=time.time(); bad=0
    for epoch in range(max_epochs):
        net.train(); total=0
        for ix in torch.randperm(len(a),device=DEVICE).split(256):
            optimizer.zero_grad(set_to_none=True)
            out=net(xt[ix]); loss=criterion(out,yt[ix]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5)
            optimizer.step(); total+=loss.item()*len(ix)
        net.eval()
        with torch.no_grad(): pv=net(xv).cpu().numpy()
        metric=mean_squared_error(target[b],pv)**.5*1000 if task=='regression' else roc_auc_score(y[b],pv)
        cost=metric if task=='regression' else -metric
        history.append({'epoch':epoch+1,'train_loss':total/len(a),'validation_metric':float(metric)})
        if cost<best-1e-6:
            best=cost; state=copy.deepcopy(net.cpu().state_dict()); net.to(DEVICE); best_epoch=epoch+1; bad=0
        else: bad+=1
        if (epoch+1)%20==0: print(name,'epoch',epoch+1,'validation',round(metric,6),'best',round(abs(best),6),'seconds',round(time.time()-start),flush=True)
        if bad>=patience: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): pv=net(xv).cpu().numpy()
    if task=='classification': pv=1/(1+np.exp(-np.clip(pv,-30,30)))
    else: pv=pv*1000
    record={'name':name,'task':task,'hidden':list(hidden),'dropout':dropout,'lr':lr,'weight_decay':weight_decay,'seed':seed,'best_epoch':best_epoch,'metric':float(abs(best)),'seconds':time.time()-start,'history':history}
    Path('checkpoints').mkdir(exist_ok=True)
    torch.save({'state_dict':state,'config':record,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist()},f'checkpoints/{name}.pt')
    np.save(f'checkpoints/{name}_validation.npy',pv)
    print('FINISHED',name,'best epoch',best_epoch,'metric',abs(best),flush=True)
    return record,pv

if __name__=='__main__':
    f=np.load('tmp/train_features.npz')['features']; y=np.load('train_label.npy'); e=np.load('train_energy.npy')
    sp=np.load('initial_split.npz'); a,b=sp['train'],sp['validation']
    records=[]
    experiments=[('classification',(128,64),.1,.001,1e-3,'classifier_mlp'),
                 ('classification',(64,32),.15,.001,1e-2,'classifier_small'),
                 ('regression',(128,64),.0,.0005,1e-4,'energy_mlp'),
                 ('regression',(64,32),.0,.0005,.001,'energy_small')]
    for task,hidden,dropout,lr,wd,name in experiments:
        rec,p=fit_one(f,e if task=='regression' else y,a,b,task,hidden,dropout,lr,wd,name=name,max_epochs=240 if task=='regression' else 180,patience=40 if task=='regression' else 30)
        records.append(rec)
        Path('results').mkdir(exist_ok=True)
        Path('results/torch_experiments.json').write_text(json.dumps(records,indent=2))
