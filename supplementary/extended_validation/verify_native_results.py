"""Audit archived native emcee results and match the prespecified toy inputs."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
P=Path(__file__).resolve().parent
r=json.loads((P/'native_bayes_results.json').read_text()); a=r['records']
with np.load(P/'native_bayes_toys.npz') as z:
    ids=np.array([v['id'] for v in a]); q=np.array([v['qmc'] for v in a]); u=np.array([v['emcee_ul'] for v in a]); d=u-q
    assert len(a)==24 and len(set(ids))==24 and np.array_equal(ids,z['ids']) and np.array_equal(q,z['qmc'])
assert np.isfinite(d).all() and np.array_equal(d,[v['difference'] for v in a])
assert all(v['fit_valid'] and v['autocorr_length_check'] and v['chain_length_per_walker']>50*max(v['tau']) for v in a)
mean=float(d.mean()); h=float(t.ppf(.975,23)*d.std(ddof=1)/np.sqrt(24))
res={'n':len(a),'prespecified_inputs_match':True,'valid_fits':24,'autocorr_length_checks':24,'mean_difference':mean,'paired_t95':[mean-h,mean+h],'mae':float(abs(d).mean()),'rmse':float(np.sqrt(np.mean(d*d))),'max_abs_difference':float(abs(d).max()),'median_qmc_subset':float(np.median(q)),'median_emcee_subset':float(np.median(u)),'acceptance_range':[min(v['acceptance'] for v in a),max(v['acceptance'] for v in a)],'minimum_chain_length_over_max_tau':min(v['chain_length_per_walker']/max(v['tau']) for v in a),'max_half_chain_ul_difference':max(abs(v['half_ul'][0]-v['half_ul'][1]) for v in a)}
for key in ['mean_difference','paired_t95','rmse','max_abs_difference','median_qmc_subset','median_emcee_subset']:
    assert np.allclose(res[key],r[key],rtol=1e-12,atol=1e-12),key
with np.load(P.parent/'independent'/'evidence'/'bayes_sensitivity_samples.npz') as z:
    ul=z['ul'].mean(1); assert len(ul)==500 and np.isfinite(ul).all() and np.array_equal(ul[ids],q)
    res['qmc_full_median']=float(np.median(ul));res['qmc_full_band68']=np.quantile(ul,[.16,.84]).tolist()
print(json.dumps(res,indent=2))
