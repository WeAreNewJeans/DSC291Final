"""Run with PYTHONPATH=/path/to/DSC291Final-main. Writes stdout only."""
import numpy as np
import mjd_analysis as M
from scipy.special import xlogy
from scipy.optimize import minimize, brentq
from scipy.stats import norm
from importlib.metadata import version
from pathlib import Path
for pkg in ('numpy','scipy','iminuit','emcee','matplotlib','pandas'):
 print(pkg,version(pkg))
p=np.load(Path(M.DATA)/'final_project_predictions.npy')
idx=np.load(Path(M.DATA)/'final_cohort_indices.npz')
ids=np.concatenate(list(idx.values()))
print('input',p.shape,p.dtype,'score range',p[0].min(),p[0].max(),'index range',ids.min(),ids.max(),'selected,unique,unused',len(ids),len(np.unique(ids)),35000-len(np.unique(ids)))
d=M.load(); t=.78
for k,(s,e) in d.items():
 sel=s>=t; win=(e>=100)&(e<=3000); roi=(e>=1950)&(e<2130); near=(e>=2034)&(e<2044)
 print(k,'counts all/pass/windowpass/windowfail; ROI pass/total; narrow pass/total; 1.8-2.7 MeV frac',len(s),sel.sum(),(sel&win).sum(),(~sel&win).sum(),(sel&roi).sum(),roi.sum(),(sel&near).sum(),near.sum(),np.mean((e>=1800)&(e<2700)))
em=M.energy_model(np.r_[d['A'][1],d['B'][1]])
print('scale',em.lin,em.lin_cov,'scale diff Q',em.mu(M.Q_BB)-M.Q_BB)
for name,f in em.fits:print(name,'valid',f.valid,'raw bias',f.mu-f.E0)
tp=M.passfail_acceptance(*d['A'][::-1],t,1592.5)[0]
st=M.build_setup(d,t,em,tp); fit=M.fit(st); theta=np.array(fit.values); mu=M.expected_counts(st,*theta)
mask=mu>1e-9; n=st.n_target; edges=st.edges
print('unsupported', [(edges[i],edges[i+1],n[i]) for i in np.flatnonzero(~mask & (n>0))])
print('cov sum std',np.sqrt(np.asarray(fit.covariance).sum()), 'naive',np.linalg.norm(fit.errors))
for k in 'ABC':
 r=(edges[:-1]>=2034)&(edges[1:]<=2044)
 print('roi narrow',k,theta['ABC'.index(k)]*sum(st.templates[k][r])/st.n_ref[k], 'smooth-raw total',sum(st.templates[k])-sum(st.raw[k]))
# Independent likelihood in additive parameter eta = profiled expected count. Root from eta^2+(V-mu)*eta - n*V=0.
H=np.vstack([st.templates[k]/st.n_ref[k] for k in 'ABC']+[st.signal_pdf])
W=np.vstack([st.tvar[k]/st.n_ref[k]**2 for k in 'ABC'])
sc=np.array([1000,1000,1000,5])
def obj(x):
 a=x*sc
 m=np.maximum(a@H,1e-12); V=a[:3]**2@W
 eta=np.maximum((m-V+np.sqrt((m-V)**2+4*V*n))/2,1e-12)
 cost=2*np.sum(eta-n+xlogy(n,n/eta))+np.sum((eta[V>0]-m[V>0])**2/V[V>0])
 return cost+((a[0]-1350)/100)**2+((a[1]-770)/270)**2
def opt(s=None):
 return minimize(obj,[1.3,.8,1,1 if s is None else s/5],bounds=[(0,None)]*3+([(0,None)] if s is None else [(s/5,s/5)]),method='Nelder-Mead',options={'xatol':1e-8,'fatol':1e-9})
o=opt(); print('SciPy fit',o.success,o.x*sc,o.fun,'q0',opt(0).fun-o.fun,'UL',brentq(lambda s:opt(s).fun-o.fun-norm.ppf(.9)**2,5,15))
def dev(st,mu):
 n=st.n_target[mask]; mu=mu[mask]; nz=n>0
 if (mu[nz]==0).any():return np.inf
 return 2*(np.sum(mu-n)+np.sum(n[nz]*np.log(n[nz]/mu[nz])))
def cum(st,mu):
 return np.abs(np.cumsum(st.n_target-mu)).max()
D=dev(st,mu); C=cum(st,mu); rng=np.random.default_rng(3); ds=[]; cs=[]; valid=[]
for _ in range(500):
 toy=M.toy_setup(st,theta,rng); fm=M.fit(toy); mt=M.expected_counts(toy,*fm.values)
 ds.append(dev(toy,mt)); cs.append(cum(toy,mt));valid.append(fm.valid)
a=np.array(ds)
print('GOF observed',D,'inf',np.isinf(a).sum(),'finite+exceed',sum(np.isfinite(a)&(a>=D)),'total exceed',sum(a>=D),'fit valid',sum(valid),'all-bin cumulative max and exceed',C,sum(np.array(cs)>=C))
