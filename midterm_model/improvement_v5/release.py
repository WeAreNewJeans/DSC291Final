"""Export, verify and stream final predictions without changing class scores."""
import os,sys,json,hashlib,time
os.environ['OMP_NUM_THREADS']='4';os.environ['LOKY_MAX_CPU_COUNT']='4'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch,joblib
from models import TorchTreeEnsemble
from improvement_v3.native_classifier import lightgbm_to_torch
from improvement_v2.native_models import RadialBasisGate
from improvement_v5.experiments import NOISE,R
from improvement_v5.candidate import transform,predict
from improvement_v5.native import load
torch.set_num_threads(4)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def native_prediction(native,t):
    with torch.inference_mode():return tuple(v.numpy() for v in native(*(torch.from_numpy(t[k]) for k in ['old','X','J','Q'])))

def run():
    assert json.loads((R/'results/test_metrics.json').read_text())['release_approved']
    frozen=json.loads((R/'frozen_candidate.json').read_text())
    for path,h in frozen['source_sha256'].items():assert sha(path)==h
    source=R/'checkpoints/energy_v5.joblib';model=joblib.load(source)
    pt=R/'checkpoints/energy_v5.pt'
    if not pt.exists():
        payload={'multiclass':lightgbm_to_torch(model['gate']).payload(),
                 'svm':{k:v.cpu() for k,v in RadialBasisGate.from_pipeline(model['svm'],NOISE).state_dict().items()},
                 'experts':[TorchTreeEnsemble.from_sklearn(m).payload() for m in model['experts']],
                 'rare_index':int(np.argmax(model['clusters'].cluster_centers_[:,0])),
                 'reference_checkpoint_sha256':sha(source),'description':'Frozen v5 physics calibration / electronic-noise consensus. Trees and SVM fitted with their native optimizers, exported to PyTorch.'}
        torch.save(payload,pt)
    native=load(pt);baseline=np.load('improvement_v3/submission/final_project_predictions.npy')
    output=R/'submission/final_project_predictions.npy';output.parent.mkdir(exist_ok=True)
    assert not output.exists(),'Existing v5 submission must be preserved; run audit/replay instead.'
    raw=np.load('final_project_waveform.npy',mmap_mode='r');energies=np.empty(len(raw),dtype=np.float32)
    maxdiff=0.;maxprob=0.;flips=0;starttime=time.time()
    for start in range(0,len(raw),500):
        t=transform(raw[start:start+500]);reference,rq=predict(model,t['Q'],t['X'],t['J'],t['old']);p,q=native_prediction(native,t)
        maxdiff=max(maxdiff,float(abs(p-reference).max()));maxprob=max(maxprob,float(abs(q-rq).max()));flips+=int(sum((q>.5)!=(rq>.5)))
        assert np.allclose(p,reference,atol=.002,rtol=1e-6),(start,maxdiff)
        energies[start:start+len(p)]=p
        if start%5000==0:print('Verified final rows',start+len(p),'elapsed',round(time.time()-starttime,1),flush=True)
    assert flips==0
    combined=np.empty_like(baseline);combined[0]=baseline[0];combined[1]=energies
    assert combined.shape==(2,35000) and combined.dtype==baseline.dtype
    assert np.isfinite(combined).all() and ((combined[0]>=0)&(combined[0]<=1)).all()
    assert combined[0].tobytes()==baseline[0].tobytes()
    # Nonsequential raw-row recomputation checks row alignment independently of
    # the contiguous inference loop, with labels unavailable.
    ids=np.random.default_rng(20261031).choice(len(raw),32,replace=False)
    t=transform(raw[ids]);p,q=native_prediction(native,t)
    assert np.allclose(p,combined[1,ids],atol=.002,rtol=1e-6)
    with output.open('wb') as f:np.save(f,combined)
    convenience=Path('final_project_predictions_v5.npy');assert not convenience.exists()
    with convenience.open('wb') as f:np.save(f,combined)
    assert sha(output)==sha(convenience)
    reloaded=np.load(output);assert np.array_equal(reloaded,combined)
    audit={'shape':list(combined.shape),'dtype':str(combined.dtype),'all_finite':True,'score_range':[float(combined[0].min()),float(combined[0].max())],
           'energy_range_keV':[float(combined[1].min()),float(combined[1].max())],'classification_row_bitwise_v3':True,
           'reference_native_all_final_rows_max_energy_difference_keV':maxdiff,'reference_native_max_probability_difference':maxprob,
           'rare_route_disagreements':flips,'fresh_nonsequential_raw_rows':ids.tolist(),'fresh_row_alignment_passed':True,
           'prediction_sha256':sha(output),'source_waveform_sha256':sha('final_project_waveform.npy'),
           'pytorch_checkpoint_sha256':sha(pt),'reference_checkpoint_sha256':sha(source),
           'hidden_truth_used':False,'gradescope_submission_performed':False,'seconds':time.time()-starttime}
    (R/'results/prediction_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':run()
