"""Native PyTorch inference for the selected neural/boosted-tree hybrids.

Tree routing uses hard threshold activations. The neural branches are trained
with backpropagation; tree branches are fitted by gradient boosting and exported
without approximation. Waveforms are represented by 354 stateless features and
one amplitude; all fitted neural normalization is stored in model buffers.
"""
import numpy as np
import torch
from torch import nn
from train_experiments import FeatureNetwork
from energy_neural import GainExpert

class TorchTreeEnsemble(nn.Module):
    def __init__(self,payload):
        super().__init__()
        for name,value in payload.items():
            self.register_buffer(name,value.clone())
    @classmethod
    def from_sklearn(cls,model):
        trees=[p[0].nodes for p in model._predictors]
        size=max(map(len,trees));n=len(trees)
        feature=np.zeros((n,size),dtype=np.int64)
        threshold=np.zeros((n,size),dtype=np.float64)
        left=np.zeros((n,size),dtype=np.int64);right=left.copy()
        value=np.zeros((n,size),dtype=np.float64)
        missing=np.zeros((n,size),dtype=bool)
        for i,t in enumerate(trees):
            for j,node in enumerate(t):
                feature[i,j]=int(node['feature_idx']) if not node['is_leaf'] else 0
                threshold[i,j]=node['num_threshold']
                left[i,j]=i*size+(j if node['is_leaf'] else int(node['left']))
                right[i,j]=i*size+(j if node['is_leaf'] else int(node['right']))
                value[i,j]=node['value'];missing[i,j]=node['missing_go_to_left']
        payload={
          'feature':torch.from_numpy(feature.ravel()),
          'threshold':torch.from_numpy(threshold.ravel()),
          'left':torch.from_numpy(left.ravel()),'right':torch.from_numpy(right.ravel()),
          'value':torch.from_numpy(value.ravel()),'missing_left':torch.from_numpy(missing.ravel()),
          'roots':torch.arange(n,dtype=torch.int64)*size,
          'depth':torch.tensor(max(int(t['depth'].max()) for t in trees),dtype=torch.int64),
          'baseline':torch.tensor(float(model._baseline_prediction[0,0]),dtype=torch.float64)}
        return cls(payload)
    def forward(self,x):
        nodes=self.roots.unsqueeze(0).expand(len(x),-1)
        for _ in range(int(self.depth.item())):
            v=x.gather(1,self.feature[nodes])
            go_left=torch.where(torch.isnan(v),self.missing_left[nodes],v.double()<=self.threshold[nodes])
            nodes=torch.where(go_left,self.left[nodes],self.right[nodes])
        return (self.baseline+self.value[nodes].sum(1)).float()
    def payload(self):
        return {k:v.cpu() for k,v in self.state_dict().items()}

class LabelNetwork(nn.Module):
    def __init__(self,tree,neural,columns,neural_weight=.25):
        super().__init__();self.tree=tree;self.neural=neural
        self.register_buffer('columns',torch.as_tensor(columns,dtype=torch.long))
        self.neural_weight=neural_weight
    def forward(self,x):
        f=x[:,:354]
        return (1-self.neural_weight)*torch.sigmoid(self.tree(f))+self.neural_weight*torch.sigmoid(self.neural(f[:,self.columns]))

class EnergyNetwork(nn.Module):
    def __init__(self,gate,main_tree,low_tree,neural,neural_columns,neural_weight=.25):
        super().__init__();self.gate=gate;self.main_tree=main_tree;self.low_tree=low_tree;self.neural=neural
        self.register_buffer('gate_columns',torch.tensor(np.r_[0:2,338:354],dtype=torch.long))
        self.register_buffer('neural_columns',torch.as_tensor(neural_columns,dtype=torch.long))
        self.neural_weight=neural_weight
    def forward(self,x):
        f=x[:,:354];amp=x[:,354]
        # Gate threshold 0.5 is fixed before test evaluation.
        low=torch.sigmoid(self.gate(f[:,self.gate_columns]))>.5
        main=(1-self.neural_weight)*amp*self.main_tree(f)+self.neural_weight*self.neural(f[:,self.neural_columns],amp)
        return torch.where(low,amp*self.low_tree(f),main)

def load_models(directory='checkpoints'):
    c=torch.load(f'{directory}/classifier_final.pt',map_location='cpu',weights_only=True)
    cfg=c['neural_config'];neural=FeatureNetwork(cfg['mean'],cfg['scale'],tuple(cfg['hidden']),cfg['dropout'])
    neural.load_state_dict(c['neural_state'])
    classifier=LabelNetwork(TorchTreeEnsemble(c['tree']),neural,c['columns'],c['neural_weight'])
    r=torch.load(f'{directory}/energy_final.pt',map_location='cpu',weights_only=True)
    cfg=r['neural_config'];expert=GainExpert(cfg['mean'],cfg['scale'],cfg['gain'],tuple(cfg['hidden']))
    expert.load_state_dict(r['neural_state'])
    regressor=EnergyNetwork(TorchTreeEnsemble(r['gate']),TorchTreeEnsemble(r['main_tree']),TorchTreeEnsemble(r['low_tree']),expert,r['neural_columns'],r['neural_weight'])
    return classifier.eval(),regressor.eval()
