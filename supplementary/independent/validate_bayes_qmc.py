"""Independent QMC integration of the existing profile-based approximate posterior.
Not a full Bayesian model or an emcee reproduction. Uses rounded calibration.
Usage: python validate_bayes_qmc.py /path/to/DSC291Final-main
"""
from pathlib import Path
base=Path(__file__).with_name('validate_gof.py')
exec(compile(base.read_text().split('H,W=setup(R);prior=')[0],str(base),'exec'))
from scipy.stats import qmc, norm, chi2, multivariate_t
H,W=setup(R); prior=np.array([1350.,770.]); mode,c=fit(n,H,W,prior)
# Hessian of -log posterior in scaled coordinates, numerical differences.
def cost_batch(a):
    mu=np.maximum(a@H,1e-12); V=(a[:,:3]**2)@W
    b=mu-V; eta=np.maximum((b+np.sqrt(b*b+4*V*n))/2,1e-12)
    # Stable closed-form solution near cancellation for n>0.
    sel=(b<0)&(n>0)
    np.divide(2*V*n,np.sqrt(b*b+4*V*n)-b,out=eta,where=sel)
    return 2*np.sum(eta-n+xlogy(n,n/eta),axis=1)+np.sum(np.divide((eta-mu)**2,V,out=np.zeros_like(V),where=V>0),axis=1)+np.sum(((a[:,:2]-prior)/sigma)**2,axis=1)
def lp(z): return -.5*cost_batch(np.atleast_2d(z)*scale)[0]
z=mode/scale
h=1e-3; I=np.eye(4)*h
hess=np.empty((4,4))
for i in range(4):
 for j in range(4): hess[i,j]=-(lp(z+I[i]+I[j])-lp(z+I[i]-I[j])-lp(z-I[i]+I[j])+lp(z-I[i]-I[j]))/(4*h*h)
cov=np.linalg.inv(hess)*1.7; chol=np.linalg.cholesky(cov); df=6
print('mode',mode,'proposal SD',np.sqrt(np.diag(cov))*scale,flush=True)
rows=[]
for seed in (1391,1392,1393,1394):
 u=qmc.Sobol(d=5,scramble=True,seed=seed).random_base2(16)
 zsample=z+(norm.ppf(u[:,:4])@chol.T)*np.sqrt(df/chi2.ppf(u[:,4],df))[:,None]
 zsample=zsample[np.all(zsample>=0,axis=1)]; a=zsample*scale
 lq=multivariate_t.logpdf(zsample,loc=z,shape=cov,df=df)
 lc=np.concatenate([cost_batch(chunk) for chunk in np.array_split(a, max(1,len(a)//1024))])
 logw=-.5*lc-lq;w=np.exp(logw-logw.max());w/=w.sum()
 sort=np.argsort(a[:,3]);cdf=np.cumsum(w[sort]); qs=np.interp([.16,.5,.84,.9],cdf,a[sort,3]); row={'seed':seed,'samples':len(u),'positive_samples':len(a),'importance_ess':float(1/(w@w)),'mean':float(w@a[:,3]),'quantiles_16_50_84_90':qs.tolist()};rows.append(row);print(row,flush=True)
qs=np.array([r['quantiles_16_50_84_90'] for r in rows]);out={'scope':'profile-based approximate posterior, rounded calibration, independent QMC importance integration; not original emcee nor full Bayesian marginalization','mode':mode.tolist(),'replicates':rows,'mean_quantiles':qs.mean(0).tolist(),'replicate_sd':qs.std(0,ddof=1).tolist()}
Path(__file__).with_name('bayes_qmc_results.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
