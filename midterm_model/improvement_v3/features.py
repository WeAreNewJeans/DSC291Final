"""Versioned stateless waveform morphology and noise features."""
import numpy as np
from scipy.ndimage import gaussian_filter1d,uniform_filter1d
from scipy.signal import savgol_filter,welch,find_peaks
from improvement_v2.features_v3 import enhanced_features

def extract(x):
    x=np.asarray(x,dtype=np.float32)
    old,amp,oldgroups=enhanced_features(x)
    base=np.median(x[:,64:800],axis=1)
    z=x-base[:,None];scale=np.maximum(amp,3)
    out=[];names=[]
    def add(name,v):
        v=np.asarray(v)
        if v.ndim==1:v=v[:,None]
        out.append(v);names.extend([name] if v.shape[1]==1 else [f'{name}_{j}' for j in range(v.shape[1])])
    bn=x[:,32:800]-x[:,32:800].mean(1,keepdims=True)
    sd=np.maximum(bn.std(1),.1)
    _,psd=welch(bn,nperseg=128,noverlap=64,axis=1)
    add('baseline_welch',psd[:,1:]/np.maximum(psd[:,1:].sum(1,keepdims=True),1e-6))
    edges=[-np.inf,-8,-5,-3,-2,-1.5,-1,-.5,0,.5,1,1.5,2,3,5,8,np.inf]
    add('baseline_histogram',np.column_stack([np.mean((bn>=lo)&(bn<hi),axis=1) for lo,hi in zip(edges[:-1],edges[1:])]))
    for lag in [1,2,4,8,16,32]:
        diff=bn[:,lag:]-bn[:,:-lag]
        add(f'baseline_delta_sd_{lag}',diff.std(1));add(f'baseline_delta_mad_{lag}',np.median(abs(diff),axis=1))
    add('initial_fractional',np.mean(x[:,:32]!=np.rint(x[:,:32]),axis=1))
    add('initial_derivative',np.diff(x[:,:16],axis=1)/sd[:,None])
    all_tail_res=[]
    for start in [1200,2000,2800]:
        tail=z[:,start:start+768]
        r=tail-savgol_filter(tail,31,2,axis=1)
        r=r[:,32:-32];all_tail_res.append(r)
        add(f'tail_robust_sd_{start}',np.median(abs(r-np.median(r,axis=1,keepdims=True)),axis=1)*1.4826)
        add(f'tail_noise_quantiles_{start}',np.quantile(r,[.05,.25,.5,.75,.95],axis=1).T)
        _,p=welch(r,nperseg=128,noverlap=64,axis=1)
        add(f'tail_welch_{start}',p[:,1::4]/np.maximum(p[:,1:].sum(1,keepdims=True),1e-6))
    # Fixed multiple smoothing scales preserve fast and slow current structure.
    sequences=[]
    for sigma in [1.5,3.,6.,12.]:
        charge=gaussian_filter1d(z[:,780:1400],sigma=sigma,axis=1)/scale[:,None]
        current=np.gradient(charge,axis=1)
        pos=np.maximum(current,0);total=np.maximum(pos.sum(1),1e-4)
        peak=np.argmax(current,axis=1)
        aligned=np.column_stack([current[np.arange(len(x)),np.clip(peak+off,0,current.shape[1]-1)] for off in range(-120,181,4)])
        add(f'current_aligned_sigma{sigma}',aligned)
        add(f'current_quantiles_sigma{sigma}',np.quantile(current,[.1,.5,.9,.95,.99],axis=1).T)
        add(f'peak_height_sigma{sigma}',current.max(1))
        t=np.arange(current.shape[1])[None,:];mean=(pos*t).sum(1)/total
        for order in [2,3,4]:add(f'current_moment{order}_sigma{sigma}',(pos*((t-mean[:,None])/100)**order).sum(1)/total)
        for width in [10,25,50,100]:
            near=abs(t-peak[:,None])<=width
            add(f'peak_fraction_{width}_sigma{sigma}',(pos*near).sum(1)/total)
        if sigma==3.:
            qcross=np.column_stack([np.argmax(charge>v,axis=1) for v in np.arange(.05,1.,.05)])
            add('dense_rise_crossings',(qcross-qcross[:,9,None])/100)
            sequences=np.stack([charge[:,::2],current[:,::2]*20],axis=1).astype(np.float32)
    f=np.column_stack([old,*out]).astype(np.float32)
    assert np.isfinite(f).all() and np.isfinite(sequences).all()
    groups={'original':list(range(354)),'v2':list(range(504)),
            'noise':oldgroups['baseline_noise']+list(range(504,504+64+16+12+1+15+3*(1+5+16))),
            'all':list(range(f.shape[1])),'extra_names':names}
    groups['noise']=list(map(int,groups['noise']))
    return f,amp,sequences,groups

def encode(x,batch_size=500):
    ff=[];aa=[];ss=[];groups=None
    for start in range(0,len(x),batch_size):
        f,a,s,groups=extract(x[start:start+batch_size]);ff.append(f);aa.append(a);ss.append(s)
    return np.concatenate(ff),np.concatenate(aa),np.concatenate(ss),groups
