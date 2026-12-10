"""Replay all 500 background-only inputs, check original posterior against the independent integrand, and export 24 preselected toy inputs for native emcee validation."""
import ast,types,sys,json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'independent'))
from bayes_sensitivity import H,W,R,bg,setup,fit,sigma,np,scale,logp
from calibrate_coverage import root,nref,edges
P=Path(__file__).parent
source=root/'mjd_analysis.py';tree=ast.parse(source.read_text());tree.body=[x for x in tree.body if not(isinstance(x,ast.ImportFrom) and x.module=='iminuit')];m=types.ModuleType('original_cost_only');m.__file__=str(source);sys.modules[m.__name__]=m;exec(compile(tree,str(source),'exec'),m.__dict__)
saved=np.load(P.parent/'independent'/'evidence'/'bayes_sensitivity_samples.npz');ids=np.load(P/'bayes_crosscheck_samples.npz')['ids'];old=saved['ul'].mean(1);rows=[];errs=[]
for i,seed in enumerate(saved['seeds']):
    rng=np.random.default_rng(int(seed));h,w=setup(rng.poisson(R).astype(float));p=rng.normal(bg[:2],sigma);y=rng.poisson(bg@H);th,c=fit(y,h,w,p)
    st=m.FitSetup(edges,y,{k:h[j]*nref[j] for j,k in enumerate('ABC')},{k:int(nref[j]) for j,k in enumerate('ABC')},h[3],{k:(p[j],sigma[j]) for j,k in enumerate('AB')},tvar={k:w[j]*nref[j]**2 for j,k in enumerate('ABC')});lp=m.log_posterior(st)
    rr=np.random.default_rng(int(seed)+1110);points=np.abs(th+rr.normal(size=(16,4))*[140,500,220,7]);err=max(abs(lp(a)-logp(a,h,w,y,p)) for a in points);errs.append(err);assert err<1e-7
    if i in ids:rows.append((i,y,h,w,p,th))
assert len(rows)==24
np.savez_compressed(P/'native_bayes_toys.npz',ids=ids,seeds=saved['seeds'][ids],y=np.array([a[1] for a in rows]),h=np.array([a[2] for a in rows]),w=np.array([a[3] for a in rows]),prior=np.array([a[4] for a in rows]),starts=np.array([a[5] for a in rows]),nref=nref,sigma=sigma,edges=edges,qmc=old[ids])
r={'scope':__doc__,'n_toys':500,'n_source_comparisons':8000,'max_abs_error':max(errs),'all_pass':True,'qmc_median':float(np.median(old)),'qmc_band68':np.quantile(old,[.16,.84]).tolist(),'subset_ids':ids.tolist(),'note':'Original posterior evaluated without unused Minuit import; no original emcee sampling was executed.'};(P/'bayes_source_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
