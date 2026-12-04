"""Full refit and ONE frozen supplied-test evaluation. Never tunes from test."""
import os,sys,json,time,hashlib
os.environ['OMP_NUM_THREADS']='4';os.environ['LOKY_MAX_CPU_COUNT']='4'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,joblib
from improvement_v5.candidate import transform,fit,predict
from improvement_v5.experiments import R,metrics

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def run():
    assert json.loads((R/'confirmation_decision.json').read_text())['all_pass']
    frozen=json.loads((R/'frozen_candidate.json').read_text())
    for p,h in frozen['source_sha256'].items():assert sha(p)==h,p
    out=R/'checkpoints';out.mkdir(exist_ok=True)
    checkpoint=out/'energy_v5.joblib'
    if checkpoint.exists():model=joblib.load(checkpoint)
    else:
        start=time.time();tr=transform(np.load('train_waveform_small.npy',mmap_mode='r'))
        # Identical, already full-training fitted SVM; keep the original file.
        svm=joblib.load('improvement_v2/checkpoints/energy_v2.joblib')['svm']
        model=fit(np.load('train_energy.npy'),tr['Q'],tr['X'],tr['J'],tr['old'],seed=291,svm=svm)
        joblib.dump(model,checkpoint)
        (R/'full_fit.json').write_text(json.dumps({'n':10000,'seed':291,'checkpoint_sha256':sha(checkpoint),'training_seconds':time.time()-start,'test_labels_accessed_during_fit':False,'svm_reused_from':'improvement_v2/checkpoints/energy_v2.joblib','gain_centers_keV_per_corrected_ADC':np.exp(model['clusters'].cluster_centers_[:,0]).tolist()},indent=2))
        print('Full frozen fit saved',flush=True)
    results=R/'results';results.mkdir(exist_ok=True)
    if (results/'test_metrics.json').exists():print('Final test already evaluated; replay stored evaluation only.');return
    x=np.load('test_waveform_small.npy',mmap_mode='r');p=[];amp=[];q=[]
    for start in range(0,len(x),500):
        t=transform(x[start:start+500]);pp,pq=predict(model,t['Q'],t['X'],t['J'],t['old']);p.append(pp);amp.append(t['amp']);q.append(pq)
    p=np.concatenate(p);amp=np.concatenate(amp);q=np.concatenate(q)
    # No model-selection code follows the first test target access below.
    e=np.load('test_energy.npy');low=e/amp>.8
    base=np.load('improvement_v2/results/test_predictions_v2.npy')
    if base.ndim==2:base=base[1]
    baseline=metrics(e,base,low);new=metrics(e,p,low)
    edges=np.arange(100,4005,5);h0=np.histogram(e,edges)[0];h1=np.histogram(p,edges)[0];den=np.linalg.norm(h0)*np.linalg.norm(h1)
    regions=[]
    for center in [1592,2039,2103]:
        ix=abs(e-center)<=10;regions.append({'center_keV':center,'half_width_keV':10,**(metrics(e[ix],p[ix]) if ix.any() else {'n':0})})
    release={'rmse_improves_10percent':new['rmse_keV']<=.9*baseline['rmse_keV'],
             'no_extra_above500':new['above500']<=baseline['above500'],
             'main_mae_stable':new['main_mae_keV']<=1.1*baseline['main_mae_keV'],
             'all_finite':bool(np.isfinite(p).all())}
    result={'scope':'One frozen-model supplied-test evaluation; no subsequent model changes allowed.',
            'baseline':baseline,'candidate':new,'histogram_cosine_similarity':float(np.dot(h0,h1)/den) if den else None,
            'regions':regions,'release_checks':release,'release_approved':all(release.values()),'hidden_truth_used':False}
    np.save(results/'test_energy_v5.npy',p);np.savez(results/'test_diagnostics.npz',energy=e,prediction=p,baseline=base,rare=low,probability=q,true_count=h0,pred_count=h1,histogram_edges=edges)
    (results/'test_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
