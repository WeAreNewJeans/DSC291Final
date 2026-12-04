"""54 event-local features: noise-aware peaks and fractional pulse timing.

No energies, labels, fitted population transforms, or regression checkpoints.
"""
from core import np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.isotonic import isotonic_regression


def fractional_crossings(trace,levels,start=800,stop=1300):
    segment=trace[start:stop]
    indices=np.argmax(segment[None,:]>=np.asarray(levels)[:,None],axis=1)+start
    result=[]
    for index,level in zip(indices,levels):
        if index<=start:
            result.append(float(start))
        else:
            lo=trace[index-1];hi=trace[index]
            result.append(float(index-1+np.clip((level-lo)/max(hi-lo,1e-9),0,1)))
    return np.array(result)


def extract(raw):
    x=np.asarray(raw,dtype=np.float64);z=x-x[:,32:800].mean(1,keepdims=True)
    q=z+(1-np.exp(-1/7500))*(np.cumsum(z,axis=1)-z)
    charge=np.maximum(q[:,1150:1350].mean(1),3);q=q/charge[:,None]
    n=len(x);noise_parts=[];noise_names=[];timing_parts=[];timing_names=[]
    for sigma in [2.,4.,8.]:
        sm=gaussian_filter1d(q,sigma,axis=1);cur=np.gradient(sm,axis=1)
        rows=[]
        for i in range(n):
            pre=cur[i,64:760].reshape(6,116)
            block_mad=1.4826*np.median(abs(pre-np.median(pre,axis=1,keepdims=True)),axis=1)
            ns=max(float(np.median(block_mad)),1e-7)
            segment=cur[i,800:1300];top=max(float(segment.max()),1e-7)
            peaks,properties=find_peaks(segment,prominence=max(4*ns,.04*top),distance=max(3,int(sigma)))
            peaks=peaks+800
            order=np.argsort(cur[i,peaks])[::-1];peaks=peaks[order]
            prominence=properties["prominences"][order]
            height=cur[i,peaks] if len(peaks) else np.array([])
            if len(peaks)>=2:
                lo,hi=sorted(peaks[:2]);ratio=float(height[1]/top);separation=abs(float(peaks[1]-peaks[0]))
                valley=float(cur[i,lo:hi+1].min()/top);second_prom=float(prominence[1]/max(prominence[0],1e-7))
            else:
                ratio=separation=valley=second_prom=0.
            mass=np.maximum(segment-2*ns,0)
            total=max(float(mass.sum()),1e-7)
            maxpos=int(np.argmax(segment));outside=abs(np.arange(500)-maxpos)>20
            rows.append([len(peaks),ratio,separation/100,valley,second_prom,top/ns,
                         float(mass[outside].sum()/total),float(np.maximum(-segment-2*ns,0).sum()/total),
                         float(np.quantile(block_mad,.9)/ns),float(ns/top)])
        noise_parts.append(np.asarray(rows))
        noise_names.extend([f"sigma{sigma}_{name}" for name in ["significant_peak_count","secondary_height_ratio",
                            "secondary_separation","valley_ratio","secondary_prominence_ratio","peak_SNR",
                            "charge_outside20","significant_negative_mass","noise_nonstationarity","inverse_peak_SNR"]])
        if sigma in [2.,4.]:
            rows=[]
            for i in range(n):
                levels=[.05,.1,.2,.3,.5,.7,.8,.9,.95]
                monotone=sm[i].copy()
                monotone[800:1300]=isotonic_regression(sm[i,800:1300],increasing=True)
                t=fractional_crossings(monotone,levels)
                width=max(t[7]-t[1],1)
                k=int(np.argmax(cur[i,800:1300]))+800
                a,b,c=cur[i,k-1:k+2];denom=a-2*b+c
                offset=float(np.clip(.5*(a-c)/denom,-.5,.5)) if abs(denom)>1e-12 else 0.
                peakheight=float(b-.25*(a-c)*offset)
                # Widths/asymmetry and peak-to-charge timing preserve absolute duration,
                # while fractional interpolation reduces integer-crossing quantization.
                rows.append([width/100,(t[8]-t[0])/100,(t[6]-t[2])/100,
                             (t[4]-t[1])/width,(t[7]-t[4])/width,(t[3]-t[2])/width,
                             (t[6]-t[5])/width,(k+offset-t[4])/100,peakheight,
                             float(-denom/max(b,1e-7)),float(np.sqrt(np.mean((monotone[800:1300]-sm[i,800:1300])**2))),
                             float(sm[i,min(1299,int(t[4]+width*.25))]-sm[i,max(800,int(t[4]-width*.25))])])
            timing_parts.append(np.asarray(rows))
            timing_names.extend([f"sigma{sigma}_{name}" for name in ["t10_90","t05_95","t20_80","left_asymmetry",
                                 "right_asymmetry","early_local_width","late_local_width","peak_minus_t50",
                                 "subsample_A_over_Q","peak_curvature","monotone_projection_RMSE","middle_charge_fraction"]])
    noise=np.column_stack(noise_parts).astype(np.float32);timing=np.column_stack(timing_parts).astype(np.float32)
    assert noise.shape==(n,30) and timing.shape==(n,24)
    assert np.isfinite(noise).all() and np.isfinite(timing).all()
    return {"noise_peaks":noise,"fractional_timing":timing}, {"noise_peaks":noise_names,"fractional_timing":timing_names}


def encode(raw):
    groups={"noise_peaks":[],"fractional_timing":[]}
    for start in range(0,len(raw),200):
        values,names=extract(raw[start:start+200])
        for k in groups:groups[k].append(values[k])
    return {k:np.concatenate(v) for k,v in groups.items()},names


def morphology_columns():
    # Reuse normalized charge samples and local current summaries; omit old
    # raw amplitude, pretrigger/tail noise fingerprints and energy-DSP block.
    from core import ROOT,read_json
    names=read_json(ROOT/"improvement_v6/feature_names.json")
    keep=np.load(ROOT/"improvement_v6/training_features.npz")["feature_indices"]
    prefixes=("current_quantile_warp_","A_over_Q_","peak_structure_","haar_energy_",
              "current_entropy_","current_negative_fraction_")
    return [j for j,c in enumerate(keep) if names[int(c)].startswith(prefixes)]
