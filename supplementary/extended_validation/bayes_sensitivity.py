"""Bayesian expected UL for the existing profiled-likelihood approximate posterior.
Independent SciPy/Numba QMC importance integration; rounded calibration. Not full Bayesian marginalization, not original emcee. Same background-only toy seeds as coverage stress study. Two randomized Sobol estimates per toy, escalation rule fixed in advance.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import qmc,norm,chi2,multivariate_t
from numba import njit
from calibrate_coverage import H,W,R,bg,setup,fit,sigma,n,np,scale
import json
@njit
def logp(a,H,W,n,prior):
    c=((a[0]-prior[0])/100)**2+((a[1]-prior[1])/270)**2
    for j in range(len(n)):
        mu=max(a[0]*H[0,j]+a[1]*H[1,j]+a[2]*H[2,j]+a[3]*H[3,j],1e-12)
        V=a[0]**2*W[0,j]+a[1]**2*W[1,j]+a[2]**2*W[2,j]
        b=mu-V; d=np.sqrt(b*b+4*V*n[j]); eta=(b+d)/2
        if b<0 and n[j]>0:eta=2*V*n[j]/(d-b)
        eta=max(eta,1e-12); c+=2*(eta-n[j])
        if n[j]>0:c+=2*n[j]*np.log(n[j]/eta)
        if V>0:c+=(eta-mu)**2/V
    return -.5*c
@njit
def batch(a,H,W,n,prior):
    out=np.empty(len(a))
    for i in range(len(a)):out[i]=logp(a[i],H,W,n,prior)
    return out
prior=np.array([1350.,770.]);mode,c=fit(n,H,W,prior); z=mode/scale
I=np.eye(4)*1e-3; hs=np.empty((4,4))
def lp(z):return logp(z*scale,H,W,n,prior)
for i in range(4):
 for j in range(4):hs[i,j]=-(lp(z+I[i]+I[j])-lp(z+I[i]-I[j])-lp(z-I[i]+I[j])+lp(z-I[i]-I[j]))/(4e-6)
cov=np.linalg.inv(hs)*1.7; chol=np.linalg.cholesky(cov);df=6
# A common positive-truncated proposal is handled by discarding negative samples; unnormalized weights suffice.
def estimate(y,h,w,p,theta,seed,power):
    center=theta/scale;u=qmc.Sobol(d=5,scramble=True,seed=seed).random_base2(power)
    zsample=center+(norm.ppf(u[:,:4])@chol.T)*np.sqrt(df/chi2.ppf(u[:,4],df))[:,None]
    zsample=zsample[np.all(zsample>=0,axis=1)]; a=zsample*scale
    lw=batch(a,h,w,y,p)-multivariate_t.logpdf(zsample,loc=center,shape=cov,df=df)
    weights=np.exp(lw-lw.max());weights/=weights.sum();order=np.argsort(a[:,3]);cdf=np.cumsum(weights[order]);q=float(np.interp(.9,cdf,a[order,3]));return q,float(1/(weights@weights))
def toy(seed):
    rng=np.random.default_rng(seed); h,w=setup(rng.poisson(R).astype(float));p=rng.normal(bg[:2],sigma);y=rng.poisson(bg@H);theta,c=fit(y,h,w,p)
    def run(power):return [estimate(y,h,w,p,theta,seed*3+k,power) for k in [0,1]]
    a=run(13);power=13
    if abs(a[0][0]-a[1][0])>.12 or min(a[0][1],a[1][1])<300:a=run(15);power=15
    return seed,a,power
if __name__=='__main__':
    observed=[estimate(n,H,W,prior,mode,s,16) for s in [9391,9392,9393,9394]];print('observed crosscheck',observed,flush=True)
    assert abs(np.mean([q for q,e in observed])-10.5266)<.08
    # Compile batch before fork.
    M=500
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[]
        for r in pool.map(toy,range(912601,912601+M),chunksize=5):
            rows.append(r)
            if len(rows)%100==0:print('completed',len(rows),flush=True)
    q=np.array([[v[0] for v in a] for _,a,_ in rows]); ess=np.array([[v[1] for v in a] for _,a,_ in rows]);pow=np.array([p for _,_,p in rows]);avg=q.mean(1);diff=abs(q[:,0]-q[:,1]);levels=[.025,.16,.5,.84,.975]
    rng=np.random.default_rng(112233);boots=np.median(rng.choice(avg,size=(2000,M),replace=True),axis=1);res=dict(scope=__doc__,n_toys=M,quantile_levels=levels,approx_bayes_ul_quantiles=np.quantile(avg,levels).tolist(),median_bootstrap95=np.quantile(boots,[.025,.975]).tolist(),observed_replicates=observed,median_abs_replica_difference=float(np.median(diff)),max_abs_replica_difference=float(diff.max()),q95_abs_replica_difference=float(np.quantile(diff,.95)),min_ess=float(ess.min()),median_ess=float(np.median(ess)),n_escalated=int((pow==15).sum()),n_diff_over_012=int((diff>.12).sum()),n_ess_under300=int((ess.min(1)<300).sum()))
    np.savez(Path(__file__).with_name('bayes_sensitivity_samples.npz'),seeds=np.arange(912601,912601+M),ul=q,ess=ess,power=pow);Path(__file__).with_name('bayes_sensitivity.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)
