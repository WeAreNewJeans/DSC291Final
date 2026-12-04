"""HPGe-like DSP in sample units; no label- or population-fitted quantities.

PZ step q[n]=z[n]+(1-exp(-1/tau))*sum_{k<n} z[k]. Trapezoid is
the difference of two length-L moving averages of q, separated by L+G.
Absolute time/gain calibration is unknown; no physical sampling rate is assumed.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

def features(x):
    x=np.asarray(x,dtype=np.float64);n=len(x);t=np.arange(3800)
    baseline=x[:,32:800];base=baseline.mean(1)
    slope=((baseline-base[:,None])@((np.arange(768)-383.5)))/np.sum((np.arange(768)-383.5)**2)
    z=x-base[:,None];amp=np.maximum(z[:,1150:1450].mean(1),1)
    smooth=gaussian_filter1d(z,3,axis=1)
    times=np.column_stack([np.argmax(smooth[:,800:1300]>v*amp[:,None],axis=1)+800 for v in [.05,.1,.25,.5,.75,.9,.95]])
    t50=times[:,3];rise=times[:,5]-times[:,1]
    out=[];names=[];amplitudes=[];anames=[]
    def add(name,v):
        v=np.asarray(v)
        if v.ndim==1:v=v[:,None]
        out.append(v);names.extend([name] if v.shape[1]==1 else [f'{name}_{i}' for i in range(v.shape[1])])
    def charge(name,v):
        amplitudes.append(v);anames.append(name)
    add('baseline_mean',base);add('baseline_noise',baseline.std(1));add('baseline_slope',slope)
    add('rise_times',times-1000);add('rise_10_90',rise)
    add('saturation_fraction',(x>=np.finfo(np.float16).max).mean(1))
    charge('original_mean1150_1450',amp)
    for lo,hi in [(1100,1200),(1200,1400),(1400,1600),(1600,2000),(2000,2400),(2800,3200)]:
        charge(f'height_{lo}_{hi}',z[:,lo:hi].mean(1))
    # ADC waveform integral has units ADC*samples, not charge until decay is
    # removed. Include it as a deliberately uncorrected control estimator.
    charge('uncorrected_integral800_1500',z[:,800:1500].sum(1)/500)
    indices=np.arange(n)
    for tau in [6000.,7500.,9000.]:
        for restore in ['constant','linear']:
            zz=z if restore=='constant' else z-slope[:,None]*(t[None,:]-415.5)
            cumulative=np.cumsum(zz,axis=1)
            q=zz+(1-np.exp(-1/tau))*(cumulative-zz)
            for offset in [80,160,320]:
                stop=np.clip(times[:,5]+offset,850,1750)
                # Short average after primary collection, before late pile-up.
                val=np.column_stack([q[indices,np.clip(stop+k,0,3799)] for k in range(-16,17)]).mean(1)
                charge(f'pz_{int(tau)}_{restore}_after{offset}',val)
            if restore=='linear':continue
            cs=np.pad(np.cumsum(q,axis=1),((0,0),(1,0)))
            for L in [64,128,256,384]:
                for G in [64,160,320]:
                    center=np.clip(t50+L+G//2,L+G+L,3700)
                    # Fixed mean of a 17-sample flat-top neighborhood. A short
                    # flat top will expose ballistic deficit on slow pulses.
                    v=[]
                    for off in range(-8,9):
                        end=center+off+1
                        now=(cs[indices,end]-cs[indices,end-L])/L
                        prev=(cs[indices,end-L-G]-cs[indices,end-2*L-G])/L
                        v.append(now-prev)
                    charge(f'trap_tau{int(tau)}_L{L}_G{G}',np.mean(v,axis=0))
    tail=z[:,1250:3750].reshape(n,50,50).mean(2)
    lt=np.log(np.maximum(tail,.25)/amp[:,None])
    tt=np.linspace(-1,1,50);design=np.column_stack([np.ones(50),tt,tt**2])
    coef=lt@np.linalg.pinv(design).T
    add('decay_fit',coef);add('decay_residual',np.median(abs(lt-coef@design.T),axis=1))
    add('tail_secondary_change',np.max(np.diff(tail,axis=1),axis=1)/amp)
    add('late_tail_ratio',tail[:,-1]/amp)
    A=np.column_stack(amplitudes).astype(np.float32)
    add('charge_ratios',A[:,1:]/amp[:,None])
    add('log_amplitude',np.log(amp))
    F=np.column_stack(out).astype(np.float32)
    assert np.isfinite(A).all() and np.isfinite(F).all()
    return A,F,anames,names

def encode(x):
    aa=[];ff=[]
    for i in range(0,len(x),250):
        a,f,anames,names=features(x[i:i+250]);aa.append(a);ff.append(f)
    return np.concatenate(aa),np.concatenate(ff),anames,names

def self_test():
    # Ideal single-sample injection -> exponential preamplifier -> corrected
    # charge. The flat-top must reproduce 1000 ADC within floating-point error.
    raw=np.zeros((1,3800));rho=np.exp(-1/7500)
    raw[0,1000:]=1000*rho**np.arange(2800)
    a,_,an,_=features(raw)
    j=an.index('trap_tau7500_L128_G320')
    assert abs(a[0,j]-1000)<.001,(a[0,j],j)
    # Linearity and no event-batch population dependence.
    b,_,_,_=features(raw*2)
    assert abs(b[0,j]-2*a[0,j])<.001
    return {'ideal_exponential_step_ADC':float(a[0,j]),'linearity_passed':True}
