"""Requires real iminuit/emcee; rebuild actual setup, independently verify MCMC seeds.
Run from an isolated checkout. Does not alter project outputs.
"""
import json
import numpy as np
import mjd_analysis as M
D=M.load(); sA,eA=D['A']; sB,eB=D['B']
ts=np.round(np.arange(.30,.951,.01),2)
scan=np.array([M.passfail_acceptance(eA,sA,t,1592.5)[0] for t in ts]); threshold=float(ts[np.argmin(np.abs(scan-.9))])
tpr=M.passfail_acceptance(eA,sA,threshold,1592.5)[0]; em=M.energy_model(np.r_[eA,eB]); st=M.build_setup(D,threshold,em,tpr); best=M.fit(st,minos=True)
assert best.valid, 'invalid nominal fit'
print('calibration',threshold,tpr,em.mu(M.Q_BB),em.sigma(M.Q_BB),flush=True)
print('fit',list(best.values), 'UL',M.upper_limit_profile(st)[0],flush=True)
rows=[]
for seed,steps,burn in [(i,8000,2000) for i in range(1,9)]+[(71,32000,4000),(72,32000,4000)]:
    ch,tau,acc=M.sample_posterior(st,best,nsteps=steps,burn=burn,seed=seed)
    s=ch[:,3]; r=dict(seed=seed,steps=steps,burn=burn,draws=len(s),mean=float(s.mean()),ul90=float(np.quantile(s,.9)),acceptance=float(acc),tau=np.asarray(tau).tolist());rows.append(r); print(json.dumps(r),flush=True)
print('short UL mean',np.mean([x['ul90'] for x in rows[:8]]),'SD',np.std([x['ul90'] for x in rows[:8]],ddof=1),flush=True)
