"""Check replayed round-5 results against archived evidence; no model refit."""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

def verify(archive, replay):
    result={}
    for name in ('coverage_q_samples.npz','coverage_stress_samples.npz','bayes_sensitivity_samples.npz'):
        with np.load(archive/name) as a, np.load(replay/name) as b:
            assert a.files==b.files, name
            diffs={k:float(np.max(np.abs(a[k]-b[k]))) for k in a.files}
            assert all(np.array_equal(a[k],b[k]) for k in a.files), (name,diffs)
            result[name]={'arrays':len(a.files),'scalar_values':sum(a[k].size for k in a.files),'max_abs_difference':max(diffs.values())}
    for name in ('coverage_calibration.json','coverage_stress.json','bayes_sensitivity.json'):
        a=json.loads((archive/name).read_text()); b=json.loads((replay/name).read_text())
        # Runtime and nonnumeric prose metadata may differ, numerical values may not.
        for v in (a,b):
            v.pop('elapsed_s',None); v.pop('scope',None)
        assert a==b,name
    cal=json.loads((replay/'coverage_calibration.json').read_text()); stress=json.loads((replay/'coverage_stress.json').read_text()); bayes=json.loads((replay/'bayes_sensitivity.json').read_text())
    c=cal['common_critical']; n=cal['n_per_point_per_phase']; assert n==500
    def check(q,r,cutoff):
        k=int(np.sum(q<=cutoff)); assert r['hits']==k and r['n']==len(q) and r['coverage']==k/len(q)
        ci=binomtest(k,len(q)).proportion_ci(method='wilson'); np.testing.assert_allclose(r['wilson95'],[ci.low,ci.high],rtol=0,atol=1e-12)
    with np.load(replay/'coverage_q_samples.npz') as a:
        cuts=[]
        for s in cal['grid']:
            cut=float(np.sort(a[f'cal_{s}'])[math.ceil((n+1)*.9)-1]); cuts.append(cut)
            r=cal['results'][str(s)]; assert cut==r['pointwise_critical']
            for k,v in [('nominal',cal['nominal_critical']),('pointwise',cut),('common',c)]:check(a[f'val_{s}'],r[k],v)
        assert max(cuts)==c
    with np.load(replay/'coverage_stress_samples.npz') as a:
        for case,r in stress['results'].items():
            check(a[case],r['nominal'],cal['nominal_critical']);check(a[case],r['common'],c)
        for i,k in enumerate(('nominal','common')):np.testing.assert_allclose(np.quantile(a['sensitivity'][:,i],stress['quantile_levels']),stress['background_only_ul_quantiles'][k],rtol=0,atol=1e-12)
        assert np.all(a['sensitivity'][:,1]>=a['sensitivity'][:,0]); med=np.median(a['sensitivity'],axis=0)
    with np.load(replay/'bayes_sensitivity_samples.npz') as a:
        assert np.array_equal(a['seeds'],np.arange(912601,913101))
        assert a['ul'].shape==(500,2) and np.isfinite(a['ul']).all()
        assert np.all(abs(a['ul'][:,0]-a['ul'][:,1])<=.12) and np.all(a['ess']>=300)
        np.testing.assert_allclose(np.quantile(a['ul'].mean(1),bayes['quantile_levels']),bayes['approx_bayes_ul_quantiles'],rtol=0,atol=1e-12)
        median=float(np.median(a['ul'].mean(1)))
        rng=np.random.default_rng(112233); boots=np.median(rng.choice(a['ul'].mean(1),size=(2000,500),replace=True),axis=1)
        np.testing.assert_allclose(np.quantile(boots,[.025,.975]),bayes['median_bootstrap95'],rtol=0,atol=1e-12)
    result.update({'status':'PASS: same-environment independent replay and aggregate consistency, NOT original Minuit/emcee regression','common_critical':c,'observed_UL':[cal['observed_nominal_ul'],cal['observed_candidate_common_ul']],'median_expected_UL':[float(med[0]),float(med[1]),median],'calibrated_validation_points_with_Wilson_lower_below_90pct':sum(r['common']['wilson95'][0]<.9 for r in cal['results'].values()),'coverage_universal_guarantee':False})
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('replay',type=Path);a=p.parse_args();print(json.dumps(verify(a.archive,a.replay),indent=2))
