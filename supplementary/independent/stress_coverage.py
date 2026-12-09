"""Independent off-grid and nuisance stress test, no retuning of common threshold. Also measures the cost in expected upper limit under the nominal background-only generator."""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
from calibrate_coverage import H,W,R,nref,signal,bg,setup,fit,sigma,n,np,brentq,row,NOMINAL
r=json.loads(Path(__file__).with_name('coverage_calibration.json').read_text()); COMMON=r['common_critical']; M=500
rawH=np.vstack([R/nref[:,None],signal]); cases=[('offgrid',N) for N in [4,6,9,11,15]]+[(k,N) for k in ['shiftAplusBminus','shiftAminusBplus','raw_truth'] for N in [5,10]]
def stress(args):
    case,N=args; rng=np.random.default_rng(np.random.SeedSequence([6112026,cases.index(args),N]));a=bg.copy(); truth=H
    if case=='shiftAplusBminus':a[:2]+=[100,-270]
    if case=='shiftAminusBplus':a[:2]+=[-100,270]
    a[-1]=N
    if case=='raw_truth':truth=rawH
    q=[]
    for i in range(M):
        h,w=setup(rng.poisson(R).astype(float));pr=rng.normal(a[:2],sigma); yy=rng.poisson(a@truth)
        th,c=fit(yy,h,w,pr);q.append(0. if th[-1]>N else max(0.,fit(yy,h,w,pr,fix=N)[1]-c))
    q=np.array(q);out=dict(nominal=row(q,NOMINAL),common=row(q,COMMON));print(case,N,out,flush=True);return case,N,out,q

def sensitivity(seed):
    rng=np.random.default_rng(seed); h,w=setup(rng.poisson(R).astype(float));pr=rng.normal(bg[:2],sigma);yy=rng.poisson(bg@H); a,c=fit(yy,h,w,pr)
    def lim(z):
        f=lambda s:fit(yy,h,w,pr,fix=s)[1]-c-z
        lo=a[-1];hi=max(20,lo+20)
        while f(hi)<0:hi*=2
        return brentq(f,lo,hi,xtol=1e-5)
    return lim(NOMINAL),lim(COMMON)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        out=list(pool.map(stress,cases)); sens=np.array(list(pool.map(sensitivity,range(912601,912601+M),chunksize=10)))
    rows={f'{case}_{N}':v for case,N,v,_ in out}; summ={k:np.quantile(sens[:,i],[.025,.16,.5,.84,.975]).tolist() for i,k in enumerate(['nominal','common'])};print('expected UL quantiles',summ,flush=True)
    result=dict(scope=__doc__,n_per_case=M,common_critical=COMMON,results=rows,background_only_ul_quantiles=summ,quantile_levels=[.025,.16,.5,.84,.975])
    # __doc__ here stays this script's docstring.
    Path(__file__).with_name('coverage_stress.json').write_text(json.dumps(result,indent=2));np.savez(Path(__file__).with_name('coverage_stress_samples.npz'),**{f'{c}_{N}':q for c,N,_,q in out},sensitivity=sens)
