"""Physics-led development experiments; sealed confirmation is inaccessible here."""
import os,sys,json,time,argparse
os.environ['OMP_NUM_THREADS']='4';os.environ['LOKY_MAX_CPU_COUNT']='4'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,joblib
from scipy.special import softmax
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor,LGBMClassifier
from threadpoolctl import threadpool_limits
from improvement_v3.baselines import energy_fit
threadpool_limits(4)
R=Path('improvement_v5');NOISE=np.r_[0:2,338:354,354:464].astype(int)

def inputs():
    d=np.load(R/'development.npz');dsp=np.load(R/'dsp_development.npz')
    names=json.loads((R/'dsp_feature_names.json').read_text());an=names['amplitudes']
    a=dsp['amplitudes'];f=dsp['features'];old=d['features']
    # A short integration avoids incorporating secondary tail charge.
    q=np.maximum(a[:,an.index('pz_7500_constant_after80')],1)
    design=np.column_stack([old[:,NOISE],f])
    robust=np.load('improvement_v4/robust_training.npz')['features'][d['ids']]
    joint=np.column_stack([design,robust])
    raw=np.load('train_waveform_small.npy',mmap_mode='r')[d['ids']].astype(np.float32)
    z=raw-raw[:,:800].mean(1)[:,None]
    linear=z[:,800:1600].reshape(len(z),200,4).mean(2)/1000
    return d,a,f,q,design,joint,linear

def metrics(e,p,low=None):
    r=p-e;z=abs(r)
    out={'n':len(e),'rmse_keV':float(np.sqrt(np.mean(r*r))),'mae_keV':float(z.mean()),'bias_keV':float(r.mean()),
         'p90_keV':float(np.quantile(z,.9)),'p99_keV':float(np.quantile(z,.99)),'p999_keV':float(np.quantile(z,.999)),
         'max_error_keV':float(z.max()),'above100':int(sum(z>100)),'above500':int(sum(z>500))}
    if low is not None:
        out['main_mae_keV']=float(z[~low].mean());out['rare_n']=int(low.sum())
        out['rare_rmse_keV']=float(np.sqrt(np.mean(r[low]**2))) if low.any() else None
    return out

def splits(stage,d):
    if stage=='cv':
        f=np.load(R/'dev_folds.npz');return [(f'cv{i}',f[f'train_{i}'],f[f'val_{i}']) for i in range(5)]
    if stage=='alternate':
        return [(f'alt{s}',*train_test_split(np.arange(len(d['energy'])),test_size=.2,stratify=d['label'],random_state=s)) for s in [52031,52032,52033]]
    e=d['energy'];old=d['features'];low=e/d['amp']>.8
    rare=low;ordinary=np.random.default_rng(53031).choice(np.flatnonzero(~low),1580,replace=False)
    cohorts={'rare_high_energy':low&(e>1500),'rare_high_noise':low&(old[:,1]>=np.quantile(old[low,1],.8)),
             'rare_baseline17':low&(old[:,0]>12)&(old[:,0]<24),'rare_baseline44':low&(old[:,0]>38)&(old[:,0]<50)}
    return [(name,np.setdiff1d(np.arange(len(e)),b:=np.sort(np.r_[ordinary,np.flatnonzero(mask)])),b) for name,mask in cohorts.items()]

def fit_models(d,A,F,Q,X,J,L,a,b,seed=291):
    e=d['energy'];amp=d['amp'];low=e/amp>.8;old=d['features']
    p0,prob,ends,base=energy_fit(old,amp,e,low,a,b)
    predictions={'baseline':p0};models={'baseline':base};aux={'baseline_probability':prob,'main':ends[0],'rare':ends[1]}
    # H1: Does physics charge + rise/decay calibration improve the expert while
    # holding gain-identification constant? An oracle version is diagnostic only.
    for name,Z,charge in [('dsp_conditional',X,Q),('short_wave_linear',L,np.ones(len(e)))]:
        ee=[];expert=[]
        for flag in [False,True]:
            ix=a[low[a]==flag]
            if name=='short_wave_linear':
                model=Ridge(alpha=10,fit_intercept=True).fit(Z[ix],e[ix]);pp=model.predict(Z[b])
            else:
                model=HistGradientBoostingRegressor(max_iter=250 if flag else 500,max_leaf_nodes=15,min_samples_leaf=5,learning_rate=.06,l2_regularization=.01,early_stopping=False,random_state=seed).fit(Z[ix],e[ix]/charge[ix],sample_weight=(charge[ix]/np.median(charge[ix]))**2)
                pp=model.predict(Z[b])*charge[b]
            ee.append(pp);expert.append(model)
        predictions[name]=np.where(prob>.5,ee[1],ee[0]);models[name]=expert
        predictions[name+'_oracle']=np.where(low[b],ee[1],ee[0])
    # H2: Direct continuous gain reconstruction minimizes event-energy SSE,
    # avoiding a forced binary hard branch. Fixed architecture, no test tuning.
    direct=LGBMRegressor(n_estimators=600,num_leaves=15,min_child_samples=15,learning_rate=.04,reg_lambda=5,n_jobs=4,random_state=seed,deterministic=True,force_col_wise=True,verbosity=-1)
    direct.fit(J[a],e[a]/Q[a],sample_weight=(Q[a]/np.median(Q[a]))**2)
    predictions['direct_physics']=direct.predict(J[b])*Q[b];models['direct_physics']=direct
    # H3: Four calibration families rather than a hard-coded binary response.
    # Cluster centers/labels use fitting events only. Learned physical experts
    # retain continuous within-component calibration; soft/hard decisions compared.
    km=KMeans(4,n_init=10,random_state=seed).fit(np.log(e[a]/Q[a])[:,None])
    classes=km.labels_;centers=km.cluster_centers_[:,0]
    gate=LGBMClassifier(n_estimators=400,num_leaves=7,min_child_samples=8,learning_rate=.04,reg_lambda=5,n_jobs=4,random_state=seed,deterministic=True,force_col_wise=True,verbosity=-1)
    gate.fit(J[a],classes)
    probability=gate.predict_proba(J[b]);pieces=[];experts=[]
    for c in range(4):
        ix=a[classes==c]
        model=HistGradientBoostingRegressor(max_iter=250,max_leaf_nodes=7,min_samples_leaf=5,learning_rate=.06,l2_regularization=.1,early_stopping=False,random_state=seed).fit(X[ix],e[ix]/Q[ix],sample_weight=(Q[ix]/np.median(Q[ix]))**2)
        pieces.append(model.predict(X[b])*Q[b]);experts.append(model)
    pieces=np.column_stack(pieces)
    predictions['multical_soft']=(pieces*probability).sum(1)
    predictions['multical_hard']=pieces[np.arange(len(b)),np.argmax(probability,axis=1)]
    # E-range constraint is empirical support, not a universal detector bound.
    valid=pieces<=1.1*e[a].max()
    weights=probability*valid;weights=weights/np.maximum(weights.sum(1,keepdims=True),1e-12)
    predictions['multical_support_soft']=(pieces*weights).sum(1)
    models['multical']={'clusters':km,'gate':gate,'experts':experts}
    return predictions,models,aux

def run(stage):
    d,A,F,Q,X,J,L=inputs();e=d['energy'];low=e/d['amp']>.8;records=[]
    for name,a,b in splits(stage,d):
        start=time.time();folder=R/'experiments'/name;folder.mkdir(parents=True,exist_ok=True)
        cache=folder/'predictions.npz'
        if cache.exists():
            p=np.load(cache);assert np.array_equal(p['val_ids'],b);pred={k:p[k] for k in p.files if k!='val_ids'}
        else:
            pred,models,aux=fit_models(d,A,F,Q,X,J,L,a,b)
            joblib.dump(models,folder/'models.joblib');np.savez(cache,val_ids=b,**pred);np.savez(folder/'auxiliary.npz',**aux)
            np.savez(folder/'source_ids.npz',train=d['ids'][a],val=d['ids'][b])
        for variant,p in pred.items():
            records.append({'split':name,'variant':variant,**metrics(e[b],p,low[b])})
        (R/f'{stage}_metrics.json').write_text(json.dumps(records,indent=2))
        print(stage,name,'seconds',round(time.time()-start,1),[(v,round(metrics(e[b],p)['rmse_keV'],3)) for v,p in pred.items()],flush=True)
    summary=[]
    for variant in dict.fromkeys(r['variant'] for r in records):
        rr=[r for r in records if r['variant']==variant]
        summary.append({'variant':variant,'pooled_rmse_keV':float(np.sqrt(np.average([r['rmse_keV']**2 for r in rr],weights=[r['n'] for r in rr]))),
                        'split_rmse_keV':[r['rmse_keV'] for r in rr],'main_mae_keV':[r['main_mae_keV'] for r in rr],
                        'max_error_keV':max(r['max_error_keV'] for r in rr),'above500':sum(r['above500'] for r in rr),'above100':sum(r['above100'] for r in rr)})
    summary.sort(key=lambda r:r['pooled_rmse_keV']);(R/f'{stage}_summary.json').write_text(json.dumps(summary,indent=2));print('SUMMARY',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['cv','alternate','stress'],required=True);run(p.parse_args().stage)
