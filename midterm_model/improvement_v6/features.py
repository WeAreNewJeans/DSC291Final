"""Stateless primary-current representation; no energy targets/models used."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from improvement_v5.dsp import features as dsp_features

def extract(raw):
    x=np.asarray(raw,dtype=np.float64);n=len(x)
    base=x[:,32:800].mean(1);noise=np.maximum(x[:,32:800].std(1),.1)
    z=x-base[:,None];cs=np.cumsum(z,axis=1)
    q=z+(1-np.exp(-1/7500))*(cs-z)
    scale=np.maximum(q[:,1150:1350].mean(1),3)
    q=q/scale[:,None]
    out=[];names=[];seq=None
    def add(name,v):
        v=np.asarray(v)
        if v.ndim==1:v=v[:,None]
        out.append(v);names.extend([name] if v.shape[1]==1 else [f'{name}_{i}' for i in range(v.shape[1])])
    for sigma in [1.,2.,4.,8.]:
        smooth=gaussian_filter1d(q[:,760:1420],sigma=sigma,axis=1)
        current=np.gradient(smooth,axis=1)
        peak=np.argmax(current[:,40:540],axis=1)+40
        aligned=np.column_stack([current[np.arange(n),np.clip(peak+off,0,659)] for off in range(-96,161,2)])
        add(f'current_fine_sigma{sigma}',aligned)
        # Reject tiny positive noise for stable current-charge quantiles. This
        # is event-local, not a fit of target- or population-dependent thresholds.
        c=np.maximum(current-.0005,0);c[:,:40]=0;c[:,540:]=0
        total=np.maximum(c.sum(1),1e-7);cdf=np.cumsum(c,axis=1)/total[:,None]
        quant=np.column_stack([np.argmax(cdf>=v,axis=1) for v in np.linspace(.02,.98,49)])
        width=np.maximum(quant[:,-3]-quant[:,2],3)
        add(f'current_quantile_offsets_sigma{sigma}',(quant-peak[:,None])/100)
        add(f'current_quantile_warp_sigma{sigma}',(quant-quant[:,24,None])/width[:,None])
        top=current.max(1);add(f'A_over_Q_sigma{sigma}',top)
        add(f'current_negative_fraction_sigma{sigma}',np.maximum(-current[:,40:540],0).sum(1)/total)
        add(f'current_entropy_sigma{sigma}',-np.sum((c/total[:,None])*np.log(np.maximum(c/total[:,None],1e-12)),axis=1))
        # Multiple peak features test a physical multisite-pulse hypothesis.
        details=[];warp=[]
        for i in range(n):
            ix,properties=find_peaks(current[i,40:540],prominence=max(top[i]*.04,.0003),distance=3)
            ix=ix+40;heights=current[i,ix];order=np.argsort(heights)[::-1];ix=ix[order];heights=heights[order]
            h=np.pad(heights[:4],(0,max(0,4-len(heights))))/max(top[i],1e-6)
            pos=np.pad((ix[:4]-peak[i])/100,(0,max(0,4-len(ix))))
            valleys=[]
            for j in range(1,4):
                if len(ix)>j:
                    lo,hi=sorted([int(ix[0]),int(ix[j])]);valleys.append(float(current[i,lo:hi+1].min()/max(top[i],1e-6)))
                else:valleys.append(0.)
            details.append([len(ix),*h,*pos,*valleys])
            grid=np.linspace(quant[i,2]-width[i]*.25,quant[i,-3]+width[i]*.25,64)
            warp.append(np.interp(grid,np.arange(660),current[i])*width[i])
        add(f'peak_structure_sigma{sigma}',details);add(f'time_warped_current_sigma{sigma}',warp)
        # Frequency magnitudes and Haar-scale changes retain structure missed
        # by a few threshold crossing times; phase alignment is explicit.
        spec=abs(np.fft.rfft(aligned,axis=1))
        add(f'current_fft_sigma{sigma}',spec[:,1:33]/np.maximum(spec[:,0,None],1e-6))
        for block in [2,4,8,16,32]:
            a=aligned[:,:128].reshape(n,128//block,block).mean(2)
            delta=np.diff(a,axis=1)
            add(f'haar_energy_sigma{sigma}_scale{block}',np.mean(delta**2,axis=1))
        if sigma==2.:
            offsets=np.arange(-96,160)
            charge=np.column_stack([smooth[np.arange(n),np.clip(peak+o,0,659)] for o in offsets])
            cur=np.column_stack([current[np.arange(n),np.clip(peak+o,0,659)] for o in offsets])*30
            seq=np.stack([charge,cur],axis=1).astype(np.float16)
    A,F,_,_=dsp_features(raw)
    f=np.column_stack([F,*out]).astype(np.float32)
    assert np.isfinite(f).all() and np.isfinite(seq).all()
    return f,seq,['v5_dsp_'+str(i) for i in range(F.shape[1])]+names

def encode(raw):
    ff=[];ss=[]
    for i in range(0,len(raw),200):
        f,s,names=extract(raw[i:i+200]);ff.append(f);ss.append(s)
    return np.concatenate(ff),np.concatenate(ss),names
