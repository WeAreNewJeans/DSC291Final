"""Independent SciPy cross-check using rounded saved calibration, not a full notebook rerun."""
import numpy as np
from pathlib import Path
from scipy.optimize import minimize, brentq
from scipy.special import xlogy, ndtr
from scipy.stats import binomtest
import json,sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data/dsc291_revision/DSC291Final-main')
NTOY=300
p=np.load(root/'data/final_project_predictions.npy').astype(float)
idx=np.load(root/'data/final_cohort_indices.npz')
edges=np.unique(np.r_[np.arange(100,1950,10),np.arange(1950,2130,2),np.arange(2130,3005,10)])
raw={k:np.histogram(p[1,idx[k]][p[0,idx[k]]>=.78],edges)[0].astype(float) for k in ['A','B','C','Target']}
nref=np.array([len(idx[k]) for k in 'ABC']); n=raw.pop('Target'); R=np.array([raw[k] for k in 'ABC']); mid=(edges[1:]+edges[:-1])/2
roi=(mid>1950)&(mid<2130); width=np.diff(edges)[roi]; d=(mid[roi]-2040)/90
G=lambda mu,sig: np.diff(ndtr((edges-mu)/sig))
signal=.898341*G(2038.90,2.29); sep=G(2103.55,2.86)[roi]
X=np.vstack([width,width*d,sep]).T
def smooth(r):
    y=r[roi]; scale=max(y.sum()/width.sum(),.01); s=np.array([scale,scale,max(y.sum(),1.)]); XX=X*s
    def fun(x):
        z=XX[:,:2]@x[:2]; m=np.maximum(z,1e-9)+XX[:,2]*x[2]; w=2*(1-y/m)
        return 2*np.sum(m-xlogy(y,m)), np.r_[XX[:,:2].T@(w*(z>1e-9)),XX[:,2]@w]
    a=minimize(fun,[1,0,0.01],jac=True,bounds=[(None,None),(None,None),(0,None)],method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-7,'maxiter':300})
    if not a.success: a=minimize(lambda x:fun(x)[0],a.x,method='Nelder-Mead',bounds=[(None,None),(None,None),(0,None)],options={'maxiter':800,'xatol':1e-7})
    if not a.success: raise RuntimeError('smooth failed')
    out=r.copy();out[roi]=np.maximum(XX[:,:2]@a.x[:2],1e-9)+XX[:,2]*a.x[2];return out

def setup(R):
    T=np.stack([smooth(r) for r in R]); H=np.vstack([T/nref[:,None],signal]); W=R/nref[:,None]**2;W[:,roi]=0
    return H,W
scale=np.array([1000.,1000.,1000.,5.]); sigma=np.array([100.,270.])
def fit(n,H,W,prior,fix=None):
    def fun(x):
        a=x*scale; mu0=a@H;mu=np.maximum(mu0,1e-12); V=a[:3]**2@W
        b=mu-V; eta=np.maximum((b+np.sqrt(b*b+4*V*n))/2,1e-12)
        delta=eta-mu; mask=V>0; g=np.zeros_like(V);g[mask]=delta[mask]/V[mask]
        c=2*np.sum(eta-n+xlogy(n,n/eta))+np.sum(delta[mask]*g[mask])+np.sum(((a[:2]-prior)/sigma)**2)
        dm=np.where(mask,-2*g,2*(1-n/mu));dm[mu0<1e-12]=0
        grad=H@dm;grad[:3]-=2*a[:3]*(W@(g*g));grad[:2]+=2*(a[:2]-prior)/sigma**2
        return c, grad*scale
    bounds=[(0,None)]*4; x0=np.array([1.3,.8,1.,1.]);
    if fix is not None: bounds[-1]=(fix/5,fix/5);x0[-1]=fix/5
    r=minimize(fun,x0,jac=True,method='L-BFGS-B',bounds=bounds,options={'ftol':1e-12,'gtol':1e-6,'maxiter':250})
    if not r.success: r=minimize(lambda x:fun(x)[0],r.x,method='Nelder-Mead',bounds=bounds,options={'maxiter':1500,'xatol':1e-7,'fatol':1e-8})
    if not r.success:raise RuntimeError('fit failed')
    return r.x*scale,float(r.fun)
H,W=setup(R);prior=np.array([1350.,770.]);th,cost=fit(n,H,W,prior);mu=th@H;mask=mu>1e-9
ul=brentq(lambda s:fit(n,H,W,prior,fix=s)[1]-cost-1.642374415,th[-1]+.01,20)
group=np.floor((mid-100)/50).astype(int)
def stats(n,mu):
    m=mu[mask];y=n[mask];D=np.inf if np.any((m<=0)&(y>0)) else 2*np.sum(m-y+xlogy(y,np.divide(y,m,out=np.ones_like(y,dtype=float),where=m>0)))
    C=np.max(np.abs(np.cumsum(n-mu)))
    gn=np.bincount(group,weights=n);gm=np.bincount(group,weights=mu)
    L=np.max(np.abs(np.sqrt(gn+.375)-np.sqrt(gm+.375)))
    return [D,C,L]
obs=stats(n,mu);print('observed',th,cost,ul,'mask',mask.sum(),'excluded observed',n[~mask].sum(),'stats',obs,flush=True)
tilt=(mid-np.average(mid,weights=mu))/1450
alts={'null':mu,'broad_20pct_tilt':mu*(1+.20*tilt),'local_10_event_peak_2250':mu+10*G(2250,2.29),'local_20_event_peak_2250':mu+20*G(2250,2.29)}
def run(seed, scenarios):
    rng=np.random.default_rng(seed); out={k:[] for k in scenarios}
    for i in range(NTOY):
        raw=rng.poisson(R).astype(float); h,w=setup(raw); pr=rng.normal(th[:2],sigma)
        for k in scenarios:
            yy=rng.poisson(alts[k]); a,_=fit(yy,h,w,pr); out[k].append(stats(yy,a@h))
    return {k:np.array(v) for k,v in out.items()}
cal=run(12345,['null'])['null']; print('calibration finite',np.isfinite(cal).sum(0),'exceed observed',np.sum(cal>=obs,axis=0),flush=True)
crit=np.sort(cal,axis=0)[int(np.ceil(.95*NTOY))-1];print('critical',crit,flush=True)
res=run(54321,list(alts)); rows={}
for k,a in res.items():
    hits=(a>crit).sum(0); rows[k]={'rejections':hits.tolist(),'rates':(hits/NTOY).tolist(),'infinite_deviance':int(np.isinf(a[:,0]).sum()),'wilson95':[list(binomtest(int(x),NTOY).proportion_ci(method='wilson')) for x in hits]}; print(k,rows[k],flush=True)
result={'scope':'Independent SciPy substitute; rounded calibration; not exact notebook rerun','n_toys_per_ensemble':NTOY,'observed_fit':th.tolist(),'observed_ul':ul,'observed_stats':obs,'excluded_bins':int((~mask).sum()),'excluded_events':int(n[~mask].sum()),'calibration_infinite':int(np.isinf(cal[:,0]).sum()),'calibration_exceed_observed':np.sum(cal>=obs,axis=0).tolist(),'critical':[float(x) if np.isfinite(x) else 'infinity' for x in crit],'stats':['original masked deviance','max cumulative residual','max 50-keV grouped sqrt residual'],'power':rows}
Path(__file__).with_name('gof_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
