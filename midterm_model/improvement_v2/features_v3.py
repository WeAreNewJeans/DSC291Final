"""Stateless noise and decay fingerprints. No labels or fitted transforms."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from explore import features

def enhanced_features(x):
    x=np.asarray(x,dtype=np.float32)
    f,amp,raw=features(x)
    base=x[:,:800].mean(1)
    # Ignore the short interpolation transient at the beginning of some traces.
    noise=x[:,32:800]-x[:,32:800].mean(1,keepdims=True)
    var=np.maximum(np.mean(noise**2,axis=1),.01)
    extra=[];names=[]
    def add(name,v):
        v=np.asarray(v)
        if v.ndim==1:v=v[:,None]
        extra.append(v);names.extend([name] if v.shape[1]==1 else [f'{name}_{i}' for i in range(v.shape[1])])
    for lag in list(range(1,65))+[80,96,128,192,256]:
        add(f'pretrigger_acf_lag{lag}',np.mean(noise[:,lag:]*noise[:,:-lag],1)/var)
    noise_fft=np.abs(np.fft.rfft(noise,axis=1))**2
    power=np.maximum(noise_fft[:,1:].sum(1),1)
    add('noise_psd_16_bands',np.column_stack([noise_fft[:,lo:hi].sum(1)/power for lo,hi in zip(np.linspace(1,385,17,dtype=int)[:-1],np.linspace(1,385,17,dtype=int)[1:])]))
    add('noise_kurtosis',np.mean(noise**4,1)/var**2)
    add('noise_skew',np.mean(noise**3,1)/var**1.5)
    add('baseline_block_means',x[:,:800].reshape(len(x),8,100).mean(2)-base[:,None])
    add('baseline_block_sds',x[:,:800].reshape(len(x),8,100).std(2))
    add('baseline_quantiles',np.quantile(noise,[.01,.05,.25,.5,.75,.95,.99],axis=1).T/np.sqrt(var[:,None]))
    z=x-base[:,None]
    # Fit a smooth log decay on 50-sample block means. Coefficients summarize
    # channel-dependent decay without using energy or response-regime labels.
    tail=z[:,1200:3700].reshape(len(x),50,50).mean(2)
    logtail=np.log(np.maximum(tail,.25)/amp[:,None])
    time=np.linspace(-1,1,50)
    design=np.column_stack([np.ones(50),time,time**2,time**3])
    coefs=logtail@np.linalg.pinv(design).T
    add('log_decay_poly',coefs)
    residual=logtail-coefs@design.T
    add('log_decay_residual_sd',residual.std(1))
    add('log_decay_residual_max',np.max(np.abs(residual),1))
    add('tail_ratios',tail[:,::2]/amp[:,None])
    # Noise in the tail, with low-frequency charge decay removed. Baseline and
    # tail quantization differ, so retain both absolute and relative versions.
    for lo,hi in [(1200,2000),(2000,2800),(2800,3600)]:
        segment=z[:,lo:hi]
        r=segment-uniform_filter1d(segment,size=31,axis=1)
        sd=r[:,32:-32].std(1)
        add(f'tail_noise_{lo}',sd)
        add(f'tail_noise_relative_{lo}',sd/amp)
        add(f'tail_noise_ratio_{lo}',sd/np.sqrt(var))
    out=np.column_stack([f,*extra]).astype(np.float32)
    assert np.isfinite(out).all()
    groups={'original':list(range(354)),
            'baseline_noise':list(map(int,np.r_[0:2,338:354,354:354+69+16+2+16+7])),
            'all':list(range(out.shape[1])),
            'extra_names':names}
    return out,amp,groups

def encode_many(x,batch_size=1000):
    parts=[];amps=[];groups=None
    for start in range(0,len(x),batch_size):
        f,a,groups=enhanced_features(x[start:start+batch_size]);parts.append(f);amps.append(a)
    return np.concatenate(parts),np.concatenate(amps),groups
