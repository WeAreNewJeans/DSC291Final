"""Independent finite sample cross-check with SciPy, rounded saved calibration.
Fresh random seeds. Does not replace the original iminuit run.
"""
from pathlib import Path
import sys, json
# Import only independent histogram and fitting functions, without GOF execution.
base=Path(__file__).with_name('validate_gof.py')
exec(compile(base.read_text().split('H,W=setup(R);prior=')[0],str(base),'exec'))
from scipy.stats import norm
H,W=setup(R); bg,_=fit(n,H,W,np.array([1350.,770.]),fix=0)
print('background-only fit:',bg,flush=True)
NTOY=300
prob=np.r_[signal,1-signal.sum()]; assert np.all(prob>=0) and abs(prob.sum()-1)<1e-12
rows={}
for N in (3,5,10,20):
 rng=np.random.default_rng(74201+N); a=[]
 for _ in range(NTOY):
  raw=rng.poisson(R).astype(float);h,w=setup(raw);pr=rng.normal(bg[:2],sigma);b=rng.poisson(bg@H)
  exact=rng.multinomial(N,prob);assert exact.sum()==N
  counts=[exact[:-1],rng.poisson(N*signal)];record=[]
  for s in counts:
   yy=b+s; theta,c=fit(yy,h,w,pr); q=0 if theta[-1]>N else max(0,fit(yy,h,w,pr,fix=N)[1]-c)
   record.extend([theta[-1],q<=norm.ppf(.9)**2])
  a.append(record)
 a=np.array(a);out={'mean_fixed':a[:,0].mean(),'coverage_fixed':a[:,1].mean(),'mean_poisson':a[:,2].mean(),'coverage_poisson':a[:,3].mean(),'MCSE_means':(a[:,[0,2]].std(0,ddof=1)/NTOY**.5).tolist(),'paired_coverage_difference':float(np.mean(a[:,1]-a[:,3])),'paired_coverage_difference_mcse':float(np.std(a[:,1]-a[:,3],ddof=1)/NTOY**.5)}
 rows[str(N)]=out;print('injection',N,out,flush=True)
# Paired raw/smooth, common truth, with both smooth and unsmoothed generating models.
# Original raw templates have sparsity and are not asserted to be physical truth.
T=H[:3]*nref[:,None]
def raw_setup(r):return np.vstack([r/nref[:,None],signal]),r/nref[:,None]**2
Hr,Wr=raw_setup(R)
paired={}
for truth in ('smooth','raw'):
 tt=T if truth=='smooth' else R;hh=H if truth=='smooth' else Hr
 for N in (0,3,5,10,20):
  rng=np.random.default_rng(55100+N+(0 if truth=='smooth' else 200));a=[]
  for _ in range(NTOY):
   raw=rng.poisson(tt).astype(float);hs,ws=setup(raw);hr,wr=raw_setup(raw);pr=rng.normal(bg[:2],sigma);yy=rng.poisson(np.r_[bg[:3],N]@hh)
   s=fit(yy,hs,ws,pr)[0][-1];r=fit(yy,hr,wr,pr)[0][-1];a.append([s,r])
  a=np.array(a);delta=a[:,1]-a[:,0];out={'mean_smooth':a[:,0].mean(),'mean_raw':a[:,1].mean(),'raw_minus_smooth':delta.mean(),'paired_MCSE':delta.std(ddof=1)/NTOY**.5,'rmse_smooth':float(np.sqrt(np.mean((a[:,0]-N)**2))),'rmse_raw':float(np.sqrt(np.mean((a[:,1]-N)**2)))};paired[f'{truth}_{N}']=out;print('smoothing',truth,N,out,flush=True)
Path(__file__).with_name('injection_smoothing_results.json').write_text(json.dumps({'scope':'independent SciPy, rounded calibration; fresh seeds; no exact iminuit rerun','n_toys':NTOY,'fixed_vs_poisson':rows,'paired_smoothing':paired},indent=2))
