"""Native torch radial-basis response gate and conditional energy model.

The RBF units and output coefficients are fitted by SVM optimization, not Adam.
Binary probability coupling follows the mathematical update in scikit-learn's
BSD-licensed LIBSVM implementation (version 1.5.1), with vectorized torch code:
https://github.com/scikit-learn/scikit-learn/blob/1.5.1/sklearn/svm/src/libsvm/svm.cpp
"""
import numpy as np
import torch
from torch import nn
from models import TorchTreeEnsemble
from energy_neural import GainExpert

class RadialBasisGate(nn.Module):
    def __init__(self,payload):
        super().__init__()
        for key,value in payload.items():self.register_buffer(key,value.clone())
    @classmethod
    def from_pipeline(cls,pipeline,columns):
        scaler,svm=pipeline[0],pipeline[-1]
        def tensor(v):return torch.as_tensor(v,dtype=torch.float64)
        return cls({'columns':torch.tensor(columns,dtype=torch.long),'mean':tensor(scaler.mean_),'scale':tensor(scaler.scale_),
                    'support':tensor(svm.support_vectors_),'dual':tensor(svm.dual_coef_[0]),'intercept':tensor(svm.intercept_[0]),
                    'gamma':tensor(svm._gamma),'platt_a':tensor(svm.probA_[0]),'platt_b':tensor(svm.probB_[0])})
    def forward(self,f):
        # StandardScaler preserves float32 input, rounding after centering and
        # again after scaling. Match it before double-precision kernel arithmetic.
        z=(f[:,self.columns].double()-self.mean).float()
        z=(z.double()/self.scale).float().double()
        distances=(z*z).sum(1,keepdim=True)+(self.support*self.support).sum(1)[None,:]-2*z@self.support.T
        decision=torch.exp(-self.gamma*distances.clamp_min(0))@self.dual+self.intercept
        p0=torch.sigmoid(self.platt_a*decision-self.platt_b).clamp(1e-7,1-1e-7)
        p1=1-p0
        q=torch.stack([p1*p1,-p0*p1,-p0*p1,p0*p0],dim=1).reshape(-1,2,2)
        p=torch.full((len(f),2),.5,dtype=torch.float64,device=f.device)
        for _ in range(100):
            qp=torch.bmm(q,p[:,:,None]).squeeze(2)
            objective=(p*qp).sum(1)
            active=(qp-objective[:,None]).abs().max(1).values>=.0025
            if not bool(active.any()):break
            for j in range(2):
                step=torch.where(active,(objective-qp[:,j])/q[:,j,j],0)
                p[:,j]+=step
                objective=(objective+step*(step*q[:,j,j]+2*qp[:,j]))/(1+step).square()
                qp=(qp+step[:,None]*q[:,j,:])/(1+step[:,None])
                p=p/(1+step[:,None])
        return p[:,1]

class ImprovedEnergyNetwork(nn.Module):
    def __init__(self,gate,main,rare,main_columns,neural=None,neural_columns=None,neural_weight=0,soft=False):
        super().__init__();self.gate=gate;self.main=main;self.rare=rare;self.neural=neural
        self.register_buffer('expert_columns',torch.tensor(main_columns,dtype=torch.long))
        self.register_buffer('neural_columns',torch.tensor(neural_columns or [],dtype=torch.long))
        self.neural_weight=float(neural_weight);self.soft=soft
    def forward(self,f,amp):
        prob=self.gate(f)
        main=self.main(f[:,self.expert_columns])*amp
        if self.neural is not None:main=(1-self.neural_weight)*main+self.neural_weight*self.neural(f[:,self.neural_columns],amp)
        rare=self.rare(f[:,self.expert_columns])*amp
        return ((1-prob)*main+prob*rare).float() if self.soft else torch.where(prob>.5,rare,main)

class PreciseTreeGate(TorchTreeEnsemble):
    def forward(self,x):
        nodes=self.roots.unsqueeze(0).expand(len(x),-1)
        for _ in range(int(self.depth.item())):
            v=x.gather(1,self.feature[nodes])
            left=torch.where(torch.isnan(v),self.missing_left[nodes],v.double()<=self.threshold[nodes])
            nodes=torch.where(left,self.left[nodes],self.right[nodes])
        return torch.sigmoid(self.baseline+self.value[nodes].sum(1))

class GateMixture(nn.Module):
    def __init__(self,parts):
        super().__init__();self.parts=nn.ModuleList()
        for part in parts:
            self.parts.append(RadialBasisGate(part['state']) if part['kind']=='rbf' else PreciseTreeGate(part['state']))
        self.register_buffer('tree_columns',torch.tensor(list(map(int,np.r_[0:2,338:354])),dtype=torch.long))
        self.kinds=[part['kind'] for part in parts]
        self.register_buffer('weights',torch.tensor([part['weight'] for part in parts],dtype=torch.float64))
    def forward(self,f):
        probabilities=[part(f if kind=='rbf' else f[:,self.tree_columns]) for part,kind in zip(self.parts,self.kinds)]
        return sum(w*p for w,p in zip(self.weights,probabilities))

def load_improved(path='improvement_v2/checkpoints/energy_v2.pt'):
    p=torch.load(path,map_location='cpu',weights_only=True);n=None
    if p['neural'] is not None:
        c=p['neural']['config'];n=GainExpert(c['mean'],c['scale'],c['gain'],tuple(c['hidden']));n.load_state_dict(p['neural']['state_dict'])
    gate=GateMixture(p['gates']) if 'gates' in p else RadialBasisGate(p['gate'])
    return ImprovedEnergyNetwork(gate,TorchTreeEnsemble(p['main_tree']),TorchTreeEnsemble(p['rare_tree']),p['expert_columns'],n,p['neural_columns'],p['neural_weight'],p['soft']).eval()
