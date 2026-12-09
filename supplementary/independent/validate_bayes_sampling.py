"""Independent stretch sampler, rounded-calibration posterior; not emcee."""
from pathlib import Path
import sys,types,ast,json
from numba import njit
base=Path(__file__).with_name('validate_gof.py')
exec(compile(base.read_text().split('H,W=setup(R);prior=')[0],str(base),'exec'))
H,W=setup(R); prior=np.array([1350.,770.]); mode,c=fit(n,H,W,prior)
pth=root/'mjd_analysis.py'; tree=ast.parse(pth.read_text()); tree.body=[x for x in tree.body if not(isinstance(x,ast.ImportFrom) and x.module=='iminuit')]
mod=types.ModuleType('original_cost_only'); mod.__file__=str(pth); sys.modules[mod.__name__]=mod
exec(compile(tree,str(pth),'exec'),mod.__dict__)
st=mod.FitSetup(edges,n,{k:H[i]*nref[i] for i,k in enumerate('ABC')},{k:int(nref[i]) for i,k in enumerate('ABC')},H[3],mod.CALIBRATION_PRIORS,tvar={k:W[i]*nref[i]**2 for i,k in enumerate('ABC')})
original=mod.log_posterior(st)
@njit
def logp(a,H,W,n):
    for v in a:
        if v<0:return -np.inf
    c=((a[0]-1350)/100)**2+((a[1]-770)/270)**2
    for j in range(len(n)):
        mu=max(a[0]*H[0,j]+a[1]*H[1,j]+a[2]*H[2,j]+a[3]*H[3,j],1e-12)
        V=a[0]**2*W[0,j]+a[1]**2*W[1,j]+a[2]**2*W[2,j]
        b=mu-V; d=np.sqrt(b*b+4*V*n[j]); eta=(b+d)/2
        if b<0 and n[j]>0:eta=2*V*n[j]/(d-b)
        eta=max(eta,1e-12)
        c+=2*(eta-n[j]);
        if n[j]>0:c+=2*n[j]*np.log(n[j]/eta)
        if V>0:c+=(eta-mu)**2/V
    return -.5*c
rng=np.random.default_rng(561)
pts=np.abs(mode+rng.normal(size=(1000,4))*[140,500,220,7]); dif=np.array([logp(a,H,W,n)-original(a) for a in pts]); print('source logp agreement: max abs',np.max(np.abs(dif)),flush=True)
assert np.max(np.abs(dif))<1e-6
@njit
def run_chain(seed,steps,burn,mode,H,W,n):
    np.random.seed(seed); walkers=32; d=4
    x=np.empty((walkers,d)); p=np.empty(walkers); s=np.array([30.,30.,20.,1.])
    for i in range(walkers):
        x[i]=np.abs(mode+s*np.random.normal(0.,1.,d)); p[i]=logp(x[i],H,W,n)
    out=np.empty((steps-burn,walkers)); accepted=0
    for t in range(steps):
        order=np.random.permutation(walkers)
        for h in range(2):
            for k in range(16):
                i=order[h*16+k]; j=order[(1-h)*16+np.random.randint(16)]
                z=(1+np.random.random())**2/2
                prop=x[j]+z*(x[i]-x[j]); pp=logp(prop,H,W,n)
                if np.log(np.random.random())<(d-1)*np.log(z)+pp-p[i]:
                    x[i]=prop;p[i]=pp;accepted+=1
        if t>=burn:out[t-burn]=x[:,3]
    return out,accepted/(steps*walkers)
rows=[]
for seed,steps,burn in [(i,8000,2000) for i in range(1,9)]+[(71,32000,4000),(72,32000,4000)]:
    s,acc=run_chain(seed,steps,burn,mode,H,W,n); q=float(np.quantile(s,.9)); row=dict(seed=seed,steps=steps,burn=burn,draws=s.size,acceptance=acc,mean=float(s.mean()),ul90=q)
    blocks=np.array([np.quantile(b,.9) for b in np.array_split(s,min(20,len(s)//500))]);row['block_mcse_ul']=float(blocks.std(ddof=1)/np.sqrt(len(blocks)))
    rows.append(row);print(row,flush=True)
short=np.array([r['ul90'] for r in rows if r['steps']==8000]);result=dict(scope='Independent stretch sampler, not emcee. Original logp verified on same rounded-calibration SciPy templates; actual Minuit templates unknown.',max_abs_logp_difference=float(np.max(np.abs(dif))),replicates=rows,short_ul_mean=float(short.mean()),short_ul_sd=float(short.std(ddof=1)),short_ul_range=[float(short.min()),float(short.max())],original_ul_z_vs_short_mean=float((10.68-short.mean())/short.std(ddof=1)),qmc_ul=10.526618626785432)
Path(__file__).with_name('bayes_sampling_results.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
