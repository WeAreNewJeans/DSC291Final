"""Pilot conditional frequentist calibration, independent SciPy, rounded calibration.
Uses fixed plug-in background yields, Poisson reference and Gaussian auxiliary measurement fluctuations. Not a general nuisance-uniform Neyman construction.
"""
from pathlib import Path
import os,sys,json,math
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest
from time import perf_counter
SCOPE=__doc__
base=Path(__file__).with_name('validate_gof.py')
exec(compile(base.read_text().split('H,W=setup(R);prior=')[0],str(base),'exec'))
H,W=setup(R); bg,_=fit(n,H,W,np.array([1350.,770.]),fix=0)
GRID=[3,5,8,10,12,20]; M=500; NOMINAL=1.642374415
# Independent calibration/validation seed families fixed in advance.
def task(args):
    N,phase=args; rng=np.random.default_rng(np.random.SeedSequence([20261209,phase,N])); q=[]
    for i in range(M):
        h,w=setup(rng.poisson(R).astype(float)); pr=rng.normal(bg[:2],sigma)
        yy=rng.poisson(np.r_[bg[:3],N]@H)
        a,c=fit(yy,h,w,pr); q.append(0. if a[-1]>N else max(0.,fit(yy,h,w,pr,fix=N)[1]-c))
    print('DONE',N,phase,flush=True);return N,phase,np.array(q)
def row(q,c):
    k=int((q<=c).sum()); ci=binomtest(k,len(q)).proportion_ci(method='wilson');return dict(hits=k,n=len(q),coverage=k/len(q),wilson95=[ci.low,ci.high])
if __name__=='__main__':
    start=perf_counter();print('background',bg, 'grid', GRID, 'M',M,flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        cal={N:q for N,_,q in pool.map(task,[(N,0) for N in GRID])}
        crit={N:float(np.sort(q)[math.ceil((M+1)*.90)-1]) for N,q in cal.items()}; common=max(crit.values()); print('crit',crit,'common',common,flush=True)
        val={N:q for N,_,q in pool.map(task,[(N,1) for N in GRID])}
    a,c=fit(n,H,W,np.array([1350.,770.])); upper=lambda z:brentq(lambda s:fit(n,H,W,np.array([1350.,770.]),fix=s)[1]-c-z,a[-1]+1e-5,40)
    rows={str(N):dict(pointwise_critical=crit[N],nominal=row(val[N],NOMINAL),pointwise=row(val[N],crit[N]),common=row(val[N],common)) for N in GRID}
    out=dict(scope=SCOPE,grid=GRID,n_per_point_per_phase=M,nominal_critical=NOMINAL,common_critical=common,observed_nominal_ul=upper(NOMINAL),observed_candidate_common_ul=upper(common),background=bg.tolist(),results=rows,elapsed_s=perf_counter()-start)
    np.savez(Path(__file__).with_name('coverage_q_samples.npz'),**{f'cal_{k}':v for k,v in cal.items()},**{f'val_{k}':v for k,v in val.items()})
    Path(__file__).with_name('coverage_calibration.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2),flush=True)
