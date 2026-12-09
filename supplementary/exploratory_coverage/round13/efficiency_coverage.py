"""Exploratory simultaneous control-sample lower bound and count-only limit.
Assumes iid fixed-size A sample, locally linear nonnegative continuum for pass and
fail, common DEP peak energy shape in pass/fail, exact DEP-to-target efficiency
transfer, known target conditional Gaussian window fraction, independent Target,
and fixed target window. These are conditional assumptions, not verified properties
of the actual experiment. No change to nominal analysis or report.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import beta, chi2, binom, norm, poisson

P=Path(__file__).resolve().parent
T=np.round(np.arange(.30,.951,.01),2)
W=np.array([5.,10.,15.])
ALPHA_A=.05; ALPHA_Y=.05
D=ALPHA_A/(3*len(T)*len(W))
F=float(norm.cdf((2044-2038.90)/2.29)-norm.cdf((2034-2038.90)/2.29))

def lower(k,m):
    k=np.asarray(k);return np.where(k==0,0,beta.ppf(D,k,m-k+1))
def upper(k,m):
    k=np.asarray(k);return np.where(k==m,1,beta.ppf(1-D,k+1,m-k))
def eff_bound(pc,ps,fc,m,w):
    lp=np.maximum(0,lower(pc,m)-w/(30-w)*upper(ps,m)); uf=upper(fc,m)
    return np.divide(lp,lp+uf,out=np.zeros_like(lp,dtype=float),where=(lp+uf)>0)
def pu(k,e,alpha):
    return float(chi2.ppf(1-alpha,2*(int(k)+1))/2/e) if e>0 else None

def fu(k,e,alpha):
    if e<=0:return None
    lo=k;hi=max(k+1,1)
    while binom.cdf(k,hi,e)>alpha:hi*=2
    while hi-lo>1:
        mid=(lo+hi)//2
        if binom.cdf(k,mid,e)>alpha:lo=mid
        else:hi=mid
    return lo

def main(root):
    data=root/'data'; f1=data/'final_project_predictions.npy';f2=data/'final_cohort_indices.npz'
    a=np.load(f1);idx=np.load(f2);A=idx['A'];target=idx['Target'];assert not np.intersect1d(A,target).size
    s,e=a[:,A];dist=abs(e-1592.5);m=len(A); rows=[]
    for t in T:
        pas=s>=t
        for w in W:
            center=dist<w;side=(dist>=w)&(dist<30)
            pc,ps,fc=[int(z.sum()) for z in (center&pas,side&pas,center&~pas)]
            l=float(eff_bound(pc,ps,fc,m,w));rows.append(dict(threshold=float(t),halfwidth=float(w),pass_center=pc,pass_side=ps,fail_center=fc,dep_eff_lower=l))
    selected=[r for r in rows if r['threshold']==.78]; best=max(selected,key=lambda r:r['dep_eff_lower']);eps=best['dep_eff_lower']*F
    k=int(((a[0,target]>=.78)&(a[1,target]>=2034)&(a[1,target]<2044)).sum());assert k==7
    # All previous nominal values held fixed. Also show conditional floor sensitivity, not confidence bounds.
    floors=[dict(assumed_total_acceptance_floor=x,poisson90=pu(k,x,.10),fixed90=fu(k,x,.10)) for x in [.90,.8721461581168228,.80,.70,.60,.50]]
    # Synthetic checks on one control window, same multiplicity-adjusted bounds as full procedure.
    # This checks implementation only. The proof does not depend on a simulation or the chosen synthetic cases.
    rng=np.random.default_rng(20261213); M=50000; synth=[]; w=5.; fcenter=.95; side_ratio=(30-w)/w
    for tpr in [.6,.8,.9]:
        probs=np.array([70*tpr*fcenter+9,70*tpr*(1-fcenter)+9*side_ratio,70*(1-tpr)*fcenter+3])/m
        c=rng.multinomial(m,[*probs,1-probs.sum()],size=M); l=eff_bound(c[:,0],c[:,1],c[:,2],m,w); el=l*F
        for N in [5,20,40]:
            # b=0 is worst-case for the monotone count-only limit; b=2.7 also tested.
            for b in [0,2.7]:
                yp=rng.poisson(N*tpr*F+b,M); yf=rng.binomial(N,tpr*F,M)+rng.poisson(b,M)
                pp=chi2.ppf(.95,2*(yp+1))/2
                # Equivalent exact fixed-N acceptance test, includes e_lower=0 automatically.
                hitp=pp>=N*el;hitf=binom.cdf(yf,N,el)>ALPHA_Y
                synth.append(dict(tpr=tpr,N=N,background=b,n=M,control_lower_coverage=float(np.mean(l<=tpr)),poisson_coverage=float(hitp.mean()),fixed_coverage=float(hitf.mean()),median_dep_lower=float(np.median(l)),zero_lower_fraction=float(np.mean(l==0))))
    out=dict(scope=__doc__,data_hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [f1,f2]},control_size=m,threshold_count=len(T),window_count=len(W),number_one_sided_bounds=3*len(T)*len(W),alpha_control=ALPHA_A,alpha_target=ALPHA_Y,per_bound_alpha=D,target_window=[2034,2044],conditional_gaussian_fraction=F,observed_count=k,selected_threshold=.78,selected_bounds=selected,best_control_bound=best,total_acceptance_lower=eps,poisson90=pu(k,eps,ALPHA_Y),fixed90=fu(k,eps,ALPHA_Y),assumed_floor_sensitivity=floors,synthetic_results=synth,all_threshold_bounds=rows)
    (P/'efficiency_coverage_results.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in out.items() if k not in ('all_threshold_bounds','synthetic_results')},indent=2));print('synthetic minima', {key:min(r[key] for r in synth) for key in ['control_lower_coverage','poisson_coverage','fixed_coverage']})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
