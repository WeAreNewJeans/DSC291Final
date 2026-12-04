"""Audit development, freeze ONE method, then open the v5-sealed holdout once."""
import os,sys,json,hashlib,time
os.environ['OMP_NUM_THREADS']='4';os.environ['LOKY_MAX_CPU_COUNT']='4'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,joblib
from improvement_v5.experiments import inputs,metrics,R
from improvement_v5.candidate import fit,predict,transform
from improvement_v3.baselines import energy_fit

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
    checks={};evidence={};v='consensus_hard'
    for stage in ['cv','alternate','stress']:
        base=next(r for r in json.loads((R/f'{stage}_summary.json').read_text()) if r['variant']=='baseline')
        new=next(r for r in json.loads((R/f'uncertainty_{stage}_summary.json').read_text()) if r['variant']==v)
        rb=np.array(base['split_rmse_keV']);rn=np.array(new['split_rmse_keV'])
        if stage!='stress':checks[stage+'_rmse_gain_10percent']=new['pooled_rmse_keV']<=.9*base['pooled_rmse_keV']
        if stage=='cv':checks['at_most_one_cv_fold_worse_10percent']=int(sum(rn>1.1*rb))<=1
        checks[stage+'_main_mae_stable']=bool(np.all(np.array(new['main_mae_keV'])<=1.1*np.array(base['main_mae_keV'])))
        if stage!='cv':
            rawb=json.loads((R/f'{stage}_metrics.json').read_text());rawn=json.loads((R/f'uncertainty_{stage}_metrics.json').read_text())
            bb=[r for r in rawb if r['variant']=='baseline'];nn=[r for r in rawn if r['variant']==v]
            checks[stage+'_no_extra_catastrophe_counts']=all(n['above500']<=b['above500'] for b,n in zip(bb,nn))
        evidence[stage]={'baseline':base,'candidate':new}
    selection={'checks':checks,'all_pass':all(checks.values()),'evidence':evidence,
               'interpretation':'Catastrophic-frequency nondegradation compares >500-keV counts in each matched partition; individual events can change and are retained in residual diagnostics.'}
    (R/'selection_decision.json').write_text(json.dumps(selection,indent=2))
    if not all(checks.values()):print('Development gate failed; confirmation remains sealed.',checks);return
    frozen={'candidate':v,'final_seed':291,'confirmation_seeds':[291,13,47],
            'definition':'4-family KMeans log(E/PZcharge); 400-tree 7-leaf LightGBM multiclass; four 250-tree HGB continuous gain calibrations; equal-probability consensus of rare-class probability and pretrigger SVM; hard rare threshold .5 and highest-probability main family.',
            'physics':'7500-sample PZ decay; 33-sample mean 80 samples after measured t90; rise/decay/trapezoid ratios used in continuous calibration; robust block noise included in multiclass family evidence.',
            'selected_using':'8000 development IDs only; five folds, three alternate partitions, four stress partitions, explicit ablations.',
            'sealed_holdout_targets_used':False,'historical_exposure_limit':'All released events participated in earlier versions; confirmation is v5-sealed, not a new acquisition cohort.',
            'protocol_sha256':sha(R/'protocol.json'),
            'source_sha256':{str(p):sha(p) for p in [R/'candidate.py',R/'dsp.py',R/'confirm.py']}}
    path=R/'frozen_candidate.json'
    if path.exists():assert json.loads(path.read_text())==frozen,'Frozen candidate changed'
    else:path.write_text(json.dumps(frozen,indent=2))
    # Only now retrieve confirmation inputs/targets. No subsequent model changes
    # or alternative candidate evaluations are permitted from their results.
    d,A,F,Q,X,J,L=inputs();a=d['ids'];ids=np.load(R/'sealed_ids.npz')['confirmation']
    assert not np.intersect1d(a,ids).size
    raw=np.load('train_waveform_small.npy',mmap_mode='r')[ids]
    hold=transform(raw);e=np.load('train_energy.npy')[ids];low=e/hold['amp']>.8
    folder=R/'confirmation';folder.mkdir(exist_ok=True)
    p0,q0,ends,base=energy_fit(d['features'],d['amp'],d['energy'],d['energy']/d['amp']>.8,np.arange(len(a)),np.arange(0)) if False else (None,None,None,None)
    # Fit baseline to development only, using joined arrays solely to call the
    # established baseline implementation with explicit disjoint fit/val IDs.
    f=np.vstack([d['features'][:,:504],hold['old']]);amp=np.r_[d['amp'],hold['amp']];ee=np.r_[d['energy'],e];ll=ee/amp>.8
    cache=folder/'baseline.npz'
    if cache.exists():p0=np.load(cache)['prediction'];base=joblib.load(folder/'baseline.joblib')
    else:
        p0,q0,ends,base=energy_fit(f,amp,ee,ll,np.arange(len(a)),np.arange(len(a),len(ee)))
        np.savez(cache,source_ids=ids,prediction=p0);joblib.dump(base,folder/'baseline.joblib')
    records=[]
    for seed in [291,13,47]:
        start=time.time();cache=folder/f'seed_{seed}.npz'
        if cache.exists():p=np.load(cache)['prediction']
        else:
            model=fit(d['energy'],Q,X,J,d['features'],seed,svm=base['svm'] if seed==291 else None)
            p,prob=predict(model,hold['Q'],hold['X'],hold['J'],hold['old'])
            joblib.dump(model,folder/f'seed_{seed}.joblib');np.savez(cache,source_ids=ids,prediction=p,probability=prob)
        r={'seed':seed,'baseline':metrics(e,p0,low),'candidate':metrics(e,p,low)};records.append(r)
        print('CONFIRM',seed,r,'seconds',round(time.time()-start,1),flush=True)
    flags={'seed291_improves_10percent':records[0]['candidate']['rmse_keV']<=.9*records[0]['baseline']['rmse_keV'],
           'all_seeds_rmse_nondegrading':all(r['candidate']['rmse_keV']<=r['baseline']['rmse_keV'] for r in records),
           'all_seeds_main_mae_stable':all(r['candidate']['main_mae_keV']<=1.1*r['baseline']['main_mae_keV'] for r in records),
           'all_seeds_catastrophe_count_nondegrading':all(r['candidate']['above500']<=r['baseline']['above500'] for r in records),
           'all_seeds_max_error_nondegrading':all(r['candidate']['max_error_keV']<=r['baseline']['max_error_keV']+.1 for r in records)}
    result={'all_pass':all(flags.values()),'checks':flags,'records':records,'source_ids_sha256':sha(R/'sealed_ids.npz'),
            'note':'No candidate/seed selection after this confirmation; seed291 fixed before holdout opening.'}
    (R/'confirmation_decision.json').write_text(json.dumps(result,indent=2));print('DECISION',json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
