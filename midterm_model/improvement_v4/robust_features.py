"""Local cubic detrending with median block covariance to reject transients."""
import numpy as np

def extract(x):
    x=np.asarray(x,dtype=np.float64);out=[];names=[]
    def add(name,v):
        v=np.asarray(v)
        if v.ndim==1:v=v[:,None]
        out.append(v);names.extend([name] if v.shape[1]==1 else [f'{name}_{i}' for i in range(v.shape[1])])
    add('base_mean',x[:,32:800].mean(1));add('base_sd',x[:,32:800].std(1))
    n=256;t=np.linspace(-1,1,n);design=np.polynomial.legendre.legvander(t,3)
    pinv=np.linalg.pinv(design);projection=np.eye(n)-design@pinv
    lags=[1,2,3,4,6,8,12,16,24,32]
    factor=[np.diag(projection,k=l).mean() for l in [0]+lags]
    for region,starts in [('pre',range(32,545,128)),('tail',range(1250,3491,128))]:
        blocks=np.stack([x[:,lo:lo+n] for lo in starts],axis=1)
        r=blocks-(blocks@pinv.T)@design.T
        q=np.maximum(1,np.spacing(abs(blocks).astype(np.float16)).astype(float))
        qvar=((q*q-1)/12).mean(2)
        var=np.maximum(np.mean(r*r,axis=2)-qvar*factor[0],.01)
        acfs=np.stack([(np.mean(r[:,:,lag:]*r[:,:,:-lag],axis=2)-qvar*factor[i+1])/var for i,lag in enumerate(lags)],axis=2)
        sd=np.sqrt(var/factor[0])
        for quantile in [.1,.5,.9]:
            add(f'{region}_sd_q{quantile}',np.quantile(sd,quantile,axis=1))
            add(f'{region}_acf_q{quantile}',np.quantile(acfs,quantile,axis=1))
        # Summaries conditioned on quiet blocks avoid a few large late pulses.
        order=np.argsort(sd,axis=1);keep=order[:,:max(2,sd.shape[1]//2)]
        quiet=np.take_along_axis(acfs,keep[:,:,None],axis=1)
        add(f'{region}_quiet_acf',quiet.mean(1))
        add(f'{region}_quiet_sd',np.take_along_axis(sd,keep,axis=1).mean(1))
        add(f'{region}_nonstationarity',np.quantile(sd,.9,axis=1)/np.maximum(np.quantile(sd,.1,axis=1),.1))
        # Robust spectral shape: normalize each block before aggregating.
        psd=abs(np.fft.rfft(r,axis=2))**2/n-qvar[:,:,None]
        bands=np.stack([b.mean(2) for b in np.array_split(psd[:,:,1:],8,axis=2)],axis=2)
        bands=bands/np.maximum(abs(bands).mean(2,keepdims=True),.01)
        add(f'{region}_median_psd',np.median(bands,axis=1))
    f=np.column_stack(out).astype(np.float32);assert np.isfinite(f).all()
    return f,names

def encode(x):
    parts=[]
    for i in range(0,len(x),125):
        f,names=extract(x[i:i+125]);parts.append(f)
    return np.concatenate(parts),names
