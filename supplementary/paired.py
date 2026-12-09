"""Paired comparison on a common generative truth, no threshold or ROI selection."""
import copy
import numpy as np
import mjd_analysis as M
d=M.load(); e=M.energy_model(np.r_[d['A'][1],d['B'][1]]); t=.78
tp=M.passfail_acceptance(*d['A'][::-1],t,1592.5)[0]
s=M.build_setup(d,t,e,tp); bg=tuple(M.fit(s,thetaS=0).values)[:3]
for count in (0,3,5,10,20):
 rng=np.random.default_rng(173+count); rows=[]; failed=0
 for i in range(300):
  th=(*bg,float(count))
  # Both pseudo-samples use the same underlying fitted smooth ROI intensity.
  raw={k:rng.poisson(s.templates[k]).astype(float) for k in 'ABC'}
  t1=copy.copy(s);t1.n_target=rng.poisson(M.expected_counts(s,*th)).astype(float)
  t1.priors={k:(rng.normal(bg[j],s.priors[k][1]),s.priors[k][1]) for j,k in enumerate('AB')}
  t2=copy.copy(t1);t2.smooth=None
  M._set_templates(t1,raw);M._set_templates(t2,raw)
  fits=[M.fit(tt) for tt in (t1,t2)]
  failed+=int(not all(f.valid for f in fits))
  rows.append([f.values['thetaS'] for f in fits])
 a=np.array(rows); diff=a[:,1]-a[:,0]
 print(count,'mean smooth/raw',a.mean(0),'MCSE means',a.std(0,ddof=1)/len(a)**.5,'difference raw-smooth, paired MCSE',diff.mean(),diff.std(ddof=1)/len(a)**.5,'invalid pairs',failed)
