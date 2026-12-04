"""Native PyTorch inference for validated waveform tree ensembles.

These are tree/RBF models exported to torch, not trees trained by backprop.
"""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from models import TorchTreeEnsemble

class CatBoostBinary(nn.Module):
    def __init__(self,state):
        super().__init__()
        for key,value in state.items():self.register_buffer(key,value.clone())
    @classmethod
    def from_model(cls,model,json_path):
        model.save_model(str(json_path),format='json')
        info=json.loads(Path(json_path).read_text());trees=info['oblivious_trees'];depth=max(len(t['splits']) for t in trees);width=2**depth
        cols=np.zeros((len(trees),depth),dtype=np.int64);borders=np.full((len(trees),depth),np.inf);values=np.zeros((len(trees),width))
        for i,t in enumerate(trees):
            for j,s in enumerate(t['splits']):
                assert s['split_type']=='FloatFeature'
                cols[i,j]=s['float_feature_index'];borders[i,j]=s['border']
            values[i,:len(t['leaf_values'])]=t['leaf_values']
        scale,bias=info['scale_and_bias']
        state={'columns':torch.from_numpy(cols),'borders':torch.from_numpy(borders),'values':torch.from_numpy(values),'bit_weights':2**torch.arange(depth,dtype=torch.long),'scale':torch.tensor(scale,dtype=torch.float64),'bias':torch.tensor(bias[0],dtype=torch.float64)}
        return cls(state)
    def forward(self,f):
        gathered=f[:,self.columns.ravel()].reshape(len(f),*self.columns.shape)
        leaf=((gathered.double()>self.borders)*self.bit_weights).sum(2)
        tree_indices=torch.arange(len(self.values),device=f.device)[None,:]
        raw=self.values[tree_indices,leaf].sum(1)*self.scale+self.bias
        return torch.sigmoid(raw).float()

def lightgbm_to_torch(model):
    trees=[];maximum_depth=0
    for tree in model.booster_.dump_model()['tree_info']:
        nodes=[]
        def visit(node,depth):
            nonlocal maximum_depth
            maximum_depth=max(maximum_depth,depth);index=len(nodes);nodes.append(None)
            if 'leaf_value' in node:nodes[index]={'feature':0,'threshold':0.,'left':index,'right':index,'value':float(node['leaf_value']),'missing':False}
            else:
                assert node['decision_type']=='<='
                left=visit(node['left_child'],depth+1);right=visit(node['right_child'],depth+1)
                nodes[index]={'feature':int(node['split_feature']),'threshold':float(node['threshold']),'left':left,'right':right,'value':0.,'missing':bool(node['default_left'])}
            return index
        visit(tree['tree_structure'],0);trees.append(nodes)
    size=max(map(len,trees));n=len(trees)
    feature=np.zeros((n,size),dtype=np.int64);threshold=np.zeros((n,size));left=np.zeros((n,size),dtype=np.int64);right=left.copy();value=np.zeros((n,size));missing=np.zeros((n,size),dtype=bool)
    for i,t in enumerate(trees):
        for j,node in enumerate(t):
            feature[i,j]=node['feature'];threshold[i,j]=node['threshold'];left[i,j]=i*size+node['left'];right[i,j]=i*size+node['right'];value[i,j]=node['value'];missing[i,j]=node['missing']
    return TorchTreeEnsemble({'feature':torch.from_numpy(feature.ravel()),'threshold':torch.from_numpy(threshold.ravel()),'left':torch.from_numpy(left.ravel()),'right':torch.from_numpy(right.ravel()),'value':torch.from_numpy(value.ravel()),'missing_left':torch.from_numpy(missing.ravel()),'roots':torch.arange(n,dtype=torch.long)*size,'depth':torch.tensor(maximum_depth,dtype=torch.long),'baseline':torch.tensor(0.,dtype=torch.float64)})

class ClassifierV3(nn.Module):
    def __init__(self,parts):
        super().__init__();self.models=nn.ModuleList();self.kinds=[];self.columns=[];weights=[]
        for part in parts:
            self.models.append(CatBoostBinary(part['state']) if part['kind']=='catboost' else TorchTreeEnsemble(part['state']))
            self.kinds.append(part['kind']);self.columns.append(part['n_features']);weights.append(part['weight'])
        self.register_buffer('weights',torch.tensor(weights,dtype=torch.float32))
    def forward(self,f):
        scores=[]
        for model,kind,n in zip(self.models,self.kinds,self.columns):
            raw=model(f[:,:n]);scores.append(raw if kind=='catboost' else torch.sigmoid(raw))
        return sum(w*p for w,p in zip(self.weights,scores))

def load_classifier(path='improvement_v3/checkpoints/classifier_v3.pt'):
    return ClassifierV3(torch.load(path,map_location='cpu',weights_only=True)['parts']).eval()
