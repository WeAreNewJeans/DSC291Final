"""Exact tree/RBF export to PyTorch inference, not backpropagation training."""
import torch
from torch import nn
from models import TorchTreeEnsemble
from improvement_v2.native_models import RadialBasisGate

class MulticlassTrees(TorchTreeEnsemble):
    def forward(self,x):
        nodes=self.roots[None,:].expand(len(x),-1)
        for _ in range(int(self.depth.item())):
            v=x.gather(1,self.feature[nodes])
            left=torch.where(torch.isnan(v),self.missing_left[nodes],v.double()<=self.threshold[nodes])
            nodes=torch.where(left,self.left[nodes],self.right[nodes])
        raw=self.value[nodes].reshape(len(x),-1,4).sum(1)
        return torch.softmax(raw,dim=1)

class EnergyV5(nn.Module):
    def __init__(self,payload):
        super().__init__()
        self.gate=MulticlassTrees(payload['multiclass'])
        self.noise=RadialBasisGate(payload['svm'])
        self.experts=nn.ModuleList([TorchTreeEnsemble(p) for p in payload['experts']])
        self.rare=int(payload['rare_index'])
        self.register_buffer('main_indices',torch.tensor([i for i in range(4) if i!=self.rare],dtype=torch.long))
    def forward(self,old,X,J,Q):
        p=self.gate(J);q=(p[:,self.rare]+self.noise(old))/2
        pieces=torch.stack([m(X)*Q for m in self.experts],dim=1)
        choice=self.main_indices[p[:,self.main_indices].argmax(1)]
        main=pieces.gather(1,choice[:,None]).squeeze(1)
        return torch.where(q>.5,pieces[:,self.rare],main),q

def load(path='improvement_v5/checkpoints/energy_v5.pt'):
    return EnergyV5(torch.load(path,map_location='cpu',weights_only=True)).eval()
