"""Compare ensembles with fixed planted signal multiplicity and Poisson signal, using paired backgrounds."""
import numpy as np
from scipy.stats import norm
import mjd_analysis as M
d=M.load();em=M.energy_model(np.r_[d['A'][1],d['B'][1]])
tp=M.passfail_acceptance(*d['A'][::-1],.78,1592.5)[0];st=M.build_setup(d,.78,em,tp);bg=tuple(M.fit(st,thetaS=0).values)[:3]
for N in (3,5,10,20):
 rng=np.random.default_rng(33200+N); rows=[]; invalid=0
 for _ in range(400):
  toy=M.toy_setup(st,(*bg,0.),rng); base=toy.n_target.copy()
  prob=np.r_[st.signal_pdf,1-st.signal_pdf.sum()]
  samples=[rng.multinomial(N,prob)[:-1],rng.poisson(N*st.signal_pdf)]
  pair=[]
  for sig in samples:
   toy.n_target=base+sig;m=M.fit(toy);m0=M.fit(toy,thetaS=float(N))
   invalid+=not(m.valid and m0.valid)
   fitted=m.values['thetaS'];q=0 if fitted>N else max(0,m0.fval-m.fval)
   pair.extend([fitted,q<=norm.ppf(.90)**2])
  rows.append(pair)
 a=np.array(rows)
 print('N,means [fixed yield,coverage,Poisson yield,coverage],SE,invalid fits',N,a.mean(0),a.std(0,ddof=1)/20,invalid)
