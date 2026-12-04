"""Small candidate families and event-local timing reliability diagnostics."""
from core import *
from scipy.ndimage import gaussian_filter1d
from sklearn.isotonic import isotonic_regression
from classification_optimization_round4.features import fractional_crossings

OFF=np.arange(-3,4,dtype=float)
QUAD_INVERSE=np.linalg.pinv(np.column_stack([np.ones(7),OFF,OFF**2]))
OLD_NAMES=read_json(ROOT/"classification_optimization_round4/feature_names.json")["fractional_timing"]


def timing(sm,cur):
    monotone=sm.copy();monotone[800:1300]=isotonic_regression(sm[800:1300],increasing=True)
    t=fractional_crossings(monotone,[.05,.1,.2,.3,.5,.7,.8,.9,.95])
    width=max(t[7]-t[1],1);k=int(np.argmax(cur[800:1300]))+800
    a,b,c=cur[k-1:k+2];denom=a-2*b+c
    delta=float(np.clip(.5*(a-c)/denom,-.5,.5)) if abs(denom)>1e-12 else 0.
    height=float(b-.25*(a-c)*delta)
    vec=[width/100,(t[8]-t[0])/100,(t[6]-t[2])/100,(t[4]-t[1])/width,(t[7]-t[4])/width,
         (t[3]-t[2])/width,(t[6]-t[5])/width,(k+delta-t[4])/100,height,
         float(-denom/max(b,1e-7)),float(np.sqrt(np.mean((monotone[800:1300]-sm[800:1300])**2))),
         float(sm[min(1299,int(t[4]+width*.25))]-sm[max(800,int(t[4]-width*.25))])]
    return np.array(vec),t,k


def robust_sd(v):return max(float(1.4826*np.median(abs(v-np.median(v)))),1e-8)


def extract(raw):
    x=np.asarray(raw,dtype=float);z=x-x[:,32:800].mean(1,keepdims=True)
    q=z+(1-np.exp(-1/7500))*(np.cumsum(z,axis=1)-z)
    charge=np.maximum(q[:,1150:1350].mean(1),3);q/=charge[:,None]
    rows={k:[] for k in ["round4","local_quadratic","adaptive_smoothing","uncertainty_interactions","diagnostics"]}
    scales=[2.,4.,6.,8.]
    smooth={s:gaussian_filter1d(q,s,axis=1) for s in scales}
    current={s:np.gradient(smooth[s],axis=1) for s in scales}
    for i in range(len(x)):
        old=[];quad=[];inter=[];info={};alltiming={};snr={}
        for s in scales:
            sm=smooth[s][i];cur=current[s][i]
            v,t,k=timing(sm,cur);alltiming[s]=v
            noise_q=robust_sd(sm[64:760]);noise_cur=robust_sd(cur[64:760]);snr[s]=max(float(cur[k]),1e-7)/noise_cur
            if s in [2.,4.]:
                old.extend(v)
                window=cur[k-3:k+4];coef=QUAD_INVERSE@window
                delta=float(np.clip(-coef[1]/(2*coef[2]),-1,1)) if coef[2]<-1e-12 else 0.
                h=max(float(coef[0]+coef[1]*delta+coef[2]*delta**2),1e-7)
                residual=float(np.sqrt(np.mean((window-(coef[0]+coef[1]*OFF+coef[2]*OFF**2))**2)))
                curvature=max(float(-2*coef[2]/h),0.)
                quad.extend([h,curvature,(k+delta-t[4])/100,residual/noise_cur])
                slopes=np.interp(t[[1,4,7]],np.arange(3800),cur)
                uncertain=noise_q/np.maximum(slopes,1e-6)
                relative_width_uncertainty=float(np.hypot(uncertain[0],uncertain[2])/max(v[0]*100,1))
                curvature_noise=robust_sd(np.diff(cur[64:760],n=2))
                curvature_signal=max(float(-(cur[k-1]-2*cur[k]+cur[k+1])),0.)
                inter.extend([float(uncertain[1]/max(v[0]*100,1)),relative_width_uncertainty,
                              curvature_signal/curvature_noise,float((v[3]-.5)/(1+relative_width_uncertainty**2))])
                info[s]=(float(uncertain[1]),relative_width_uncertainty,curvature,noise_q)
        # Least smoothing meeting a fixed2% relative current-noise target.
        chosen=next((s for s in scales if snr[s]>=50),8.)
        rows["round4"].append(old);rows["local_quadratic"].append(quad)
        rows["uncertainty_interactions"].append(inter)
        rows["adaptive_smoothing"].append([*alltiming[chosen],chosen,1/max(snr[chosen],1e-7),float(snr[chosen]<50)])
        rel=float(x[i,32:800].std()/charge[i])
        missing=sum(not np.any(smooth[s][i,800:1300]>=.95) for s in [2.,4.])
        rows["diagnostics"].append([charge[i],rel,chosen,snr[chosen],info[2.][0],info[4.][0],
               info[2.][1],info[4.][1],abs(alltiming[2.][0]-alltiming[4.][0])*100,
               abs(alltiming[2.][8]-alltiming[4.][8])/max(alltiming[4.][8],1e-7),missing])
    arrays={k:np.asarray(v,dtype=np.float32) for k,v in rows.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    return arrays


def encode(raw):
    allrows={}
    for start in range(0,len(raw),200):
        d=extract(raw[start:start+200])
        for k,v in d.items():allrows.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in allrows.items()}


FEATURE_NAMES={
    "round4":OLD_NAMES,
    "local_quadratic":[f"sigma{s}_{v}" for s in [2.,4.] for v in ["sevenpoint_peak","sevenpoint_curvature","sevenpoint_peak_minus_t50","sevenpoint_noise_normalized_fit_residual"]],
    "adaptive_smoothing":["adaptive_"+v.split("_",1)[1] for v in OLD_NAMES[:12]]+["chosen_sigma","inverse_peak_snr","snr_target_unmet"],
    "uncertainty_interactions":[f"sigma{s}_{v}" for s in [2.,4.] for v in ["relative_t50_uncertainty","relative_rise_width_uncertainty","peak_curvature_significance","noise_shrunk_asymmetry"]],
    "diagnostics":["charge","relative_noise","adaptive_sigma","adaptive_peak_snr","t50_uncertainty_sigma2","t50_uncertainty_sigma4",
                   "width_uncertainty_sigma2","width_uncertainty_sigma4","cross_scale_width_difference_samples","cross_scale_relative_AQ_difference","missing95crossings"]}
