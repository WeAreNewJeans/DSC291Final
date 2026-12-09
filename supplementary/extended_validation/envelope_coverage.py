"""Exploratory union of raw and smooth one-sided confidence sets; independent calibration and validation. No nuisance-uniform guarantee."""
from calibrate_coverage import H,W,R,nref,signal,bg,setup,fit,sigma,n,np,brentq,row,NOMINAL
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,math
P=Path(__file__).parent
rawH=np.vstack([R/nref[:,None],signal]); prior=np.array([1350.,770.]); OLD=2.311476402967969; ROBUST=3.1648082045412025
CAL=[(m,N,0) for m in [0.,.5,1.] for N in [3,5,10,20]]
VAL=[(0.,4,0),(.25,7,0),(.5,5,0),(.75,12,0),(1.,3,0),(1.,5,0),(1.,10,0),(1.,15,0),(1.,5,1),(.5,10,-1)]
M_CAL=150;M_VAL=200;M_SENS=200

def rawsetup(r):return np.vstack([r/nref[:,None],signal]),r/nref[:,None]**2

def qstat(y,h,w,p,N):
    a,c=fit(y,h,w,p)
    return 0. if a[-1]>N else max(0.,fit(y,h,w,p,fix=N)[1]-c)

def case(args):
    phase,i,spec=args;mix,N,shift=spec;M=M_CAL if phase==0 else M_VAL
    rng=np.random.default_rng(np.random.SeedSequence([11102026,phase,i])); truth=(1-mix)*H+mix*rawH; a=bg.copy();a[-1]=N;a[:2]+=shift*np.array([100,-270]);result=[]
    for j in range(M):
        r=rng.poisson(R).astype(float);h,w=setup(r);rh,rw=rawsetup(r);p=rng.normal(a[:2],sigma);y=rng.poisson(a@truth)
        result.append([qstat(y,h,w,p,N),qstat(y,rh,rw,p,N)])
    print('DONE',phase,spec,flush=True);return np.array(result)

def lim(y,h,w,p,crit):
    a,c=fit(y,h,w,p); f=lambda s:fit(y,h,w,p,fix=s)[1]-c-crit;hi=max(20,a[-1]+20)
    while f(hi)<0:hi*=2
    return brentq(f,a[-1],hi,xtol=1e-5)

def sens(args):
    i,c=args;rng=np.random.default_rng(np.random.SeedSequence([11102026,2,i]));r=rng.poisson(R).astype(float);h,w=setup(r);rh,rw=rawsetup(r);p=rng.normal(bg[:2],sigma);y=rng.poisson(bg@H)
    return [lim(y,h,w,p,NOMINAL),lim(y,h,w,p,OLD),lim(y,h,w,p,ROBUST),max(lim(y,h,w,p,c),lim(y,rh,rw,p,c))]

def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        ca=list(pool.map(case,[(0,i,s) for i,s in enumerate(CAL)]));threshold=max(float(np.sort(a.min(1))[math.ceil(.9*(len(a)+1))-1]) for a in ca);print('FROZEN THRESHOLD',threshold,flush=True)
        va=list(pool.map(case,[(1,i,s) for i,s in enumerate(VAL)]));res={}
        for s,a in zip(VAL,va):
            res[str(s)]={'smooth_nominal':row(a[:,0],NOMINAL),'smooth_round5':row(a[:,0],OLD),'smooth_round9':row(a[:,0],ROBUST),'envelope_nominal':row(a.min(1),NOMINAL),'envelope_calibrated':row(a.min(1),threshold)}
        ss=np.array(list(pool.map(sens,[(i,threshold) for i in range(M_SENS)],chunksize=5)))
    rh,rw=rawsetup(R);obs=[lim(n,H,W,prior,NOMINAL),lim(n,H,W,prior,OLD),lim(n,H,W,prior,ROBUST),max(lim(n,H,W,prior,threshold),lim(n,rh,rw,prior,threshold))]
    out={'scope':__doc__,'calibration_cases':CAL,'evaluation_cases':VAL,'n_cal':M_CAL,'n_eval':M_VAL,'n_sens':M_SENS,'threshold':threshold,'results':res,'ul_methods':['smooth_nominal','smooth_round5','smooth_round9','envelope_calibrated'],'observed_ul':obs,'sensitivity_quantiles':np.quantile(ss,[.16,.5,.84],axis=0).tolist()}
    (P/'envelope_results.json').write_text(json.dumps(out,indent=2));np.savez(P/'envelope_samples.npz',**{f'cal_{i}':a for i,a in enumerate(ca)},**{f'val_{i}':a for i,a in enumerate(va)},sens=ss);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
