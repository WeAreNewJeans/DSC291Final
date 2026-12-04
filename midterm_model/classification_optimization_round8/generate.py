"""New full refits only after OOF selection; shared unaugmented final inference."""
from core import *
from data import original_inputs, fitting_augmented, transform
from train import estimator, CONFIG
from original_components import fresh_original_components
import argparse
import joblib
import time


def fit():
    selected=read_json(OUT/"selection.json")["selected_for_full_refit"]
    y,_,_=baseline();X=original_inputs();folder=OUT/"full_models";folder.mkdir(exist_ok=True)
    for name in selected:
        path=folder/f"{name}.joblib";assert not path.exists();started=time.time()
        multiplier=CONFIG[name]
        augmented=X if multiplier==0 else fitting_augmented(np.arange(len(y)),multiplier)
        features=np.vstack([X,augmented]);labels=np.r_[y,y];weights=np.full(len(labels),.5)
        model=estimator();print("FULL_FIT",name,features.shape,flush=True)
        model.fit(features,labels,sample_weight=weights)
        joblib.dump(model,path,compress=3)
        assert np.array_equal(model.predict_proba(X[:32]),joblib.load(path).predict_proba(X[:32]))
        write_json(folder/f"{name}.json",{"name":name,"noise_multiplier":multiplier,"original_events":len(y),
            "views":len(labels),"sample_weight_sum":float(weights.sum()),"params":model.get_params(),
            "seconds":time.time()-started,"checkpoint_sha256":sha(path),"old_models_refitted":False})
        print("FULL_SAVED",name,sha(path),flush=True)


def generate():
    selected=read_json(OUT/"selection.json")["selected_for_full_refit"]
    if not selected:
        write_json(OUT/"generation_summary.json",{"selected":[],"reason":"No fixed configuration qualified against Round7","automatic_submission":False})
        return
    assert sha(BASEFILE)==BASESHA
    original=np.load(BASEFILE,allow_pickle=False)
    energy=np.load(ROOT/"improvement_v5/submission/final_project_predictions.npy",allow_pickle=False)[1]
    assert original[1].tobytes()==energy.tobytes()
    assert np.array_equal(np.load(BASE/"final_source_rows.npy",allow_pickle=False),np.arange(35000))
    cache=np.load(ROOT/"classification_optimization_round2/candidate_generation/final_component_scores.npz",allow_pickle=False)
    old={k:cache[k] for k in ["enriched_hgb","lgbm","catboost","cat_physical"]}
    assert np.array_equal(np.load(ROOT/"classification_optimization_round2/candidate_generation/final_source_rows.npy",allow_pickle=False),np.arange(35000))
    previous=joblib.load(BASE/"full_models/noise_augmentation.joblib")
    models={n:joblib.load(OUT/"full_models"/f"{n}.joblib") for n in selected}
    reloaded={n:joblib.load(OUT/"full_models"/f"{n}.joblib") for n in selected}
    result={n:original.copy() for n in selected};solo={n:np.empty(35000) for n in selected}
    raw=np.load(ROOT/"final_project_waveform.npy",mmap_mode="r",allow_pickle=False)
    assert raw.shape==(35000,3800)
    feature_path=OUT/"final_features.npy";assert not feature_path.exists()
    feature_cache=np.lib.format.open_memmap(feature_path,mode="w+",dtype=np.float32,shape=(35000,1234))
    visited=[];started=time.time()
    for start in range(0,len(raw),500):
        stop=min(start+500,len(raw));X=transform(raw[start:stop]);feature_cache[start:stop]=X
        comp={k:v[start:stop] for k,v in old.items()};comp["physical_hgb"]=previous.predict_proba(X)[:,1]
        assert np.array_equal(ensemble(comp).astype(np.float32),original[0,start:stop]),("R7 baseline replay",start)
        for name in selected:
            p=models[name].predict_proba(X)[:,1]
            assert np.array_equal(p,reloaded[name].predict_proba(X)[:,1])
            result[name][0,start:stop]=ensemble(comp,p).astype(np.float32);solo[name][start:stop]=p
        visited.extend(range(start,stop))
        if start%2500==0:print("FINAL_CHECKPOINT_REPLAY_ROWS",stop,flush=True)
    feature_cache.flush();del feature_cache
    assert np.array_equal(visited,np.arange(35000))
    ids=np.unique(np.r_[0,499,500,17499,34999,np.random.default_rng(29803).choice(35000,27,replace=False)])
    X=transform(raw[ids]);stored=np.load(feature_path,mmap_mode="r",allow_pickle=False)
    assert np.array_equal(X,stored[ids])
    fresh=fresh_original_components(raw[ids]);fresh["physical_hgb"]=previous.predict_proba(X)[:,1]
    assert np.array_equal(ensemble(fresh).astype(np.float32),original[0,ids])
    for name,arr in result.items():
        p=reloaded[name].predict_proba(X)[:,1]
        assert np.array_equal(ensemble(fresh,p).astype(np.float32),arr[0,ids])
        assert arr.shape==(2,35000) and arr.dtype==np.float32 and np.isfinite(arr).all()
        assert ((arr[0]>=0)&(arr[0]<=1)).all() and arr[1].tobytes()==energy.tobytes()
        changed=int(np.count_nonzero(arr[0]!=original[0]));assert changed>0
        folder=OUT/f"gradescope_candidate_{name}";folder.mkdir(exist_ok=False);path=folder/"final_project_predictions.npy"
        np.save(path,arr,allow_pickle=False);assert np.array_equal(np.load(path,allow_pickle=False),arr)
        np.save(folder/"new_component_scores.npy",solo[name],allow_pickle=False)
        summary=read_json(OUT/"experiments"/name/"summary.json")
        write_json(folder/"verification.json",{"name":name,"noise_multiplier":CONFIG[name],"shape":[2,35000],"dtype":"float32",
            "all_finite":True,"classification_range":[float(arr[0].min()),float(arr[0].max())],
            "source_order_exact":True,"all35000_new_checkpoint_replay_exact":True,"all35000_round7_baseline_replay_exact":True,
            "baseline_replay_method":"Fresh R7 physical checkpoint plus unchanged original component-score caches; independent raw rows recompute every component",
            "independent_noncontiguous_raw_replay_exact":True,"independent_ids":ids.tolist(),
            "regression_row_bitwise_equal_v5_and_round7":True,"energy_sha256":hashlib.sha256(arr[1].tobytes()).hexdigest(),
            "sha256":sha(path),"checkpoint_sha256":sha(OUT/"full_models"/f"{name}.joblib"),"round7_source_sha256":BASESHA,
            "changed_classification_rows_vs_round7":changed,"oof_auc":summary["candidate_oof_auc"],"hidden_auc":"unknown",
            "automatic_submission":False,"regression_model_run":False})
        (folder/"README.md").write_text(f"Upload `final_project_predictions.npy` directly.\n\n{name}; noise multiplier {CONFIG[name]} times Round7. OOF AUC {summary['candidate_oof_auc']:.10f}. Hidden score unknown. Regression unchanged.\n",encoding="utf-8")
        print("UPLOAD_READY",str(path),sha(path),flush=True)
    np.save(OUT/"final_source_rows.npy",np.asarray(visited,dtype=np.int64),allow_pickle=False)
    write_json(OUT/"generation_summary.json",{"selected":selected,"rows":len(raw),"seconds":time.time()-started,
        "unaugmented_original_waveforms":True,"new_final_feature_cache_sha256":sha(feature_path),"automatic_submission":False})
    assert sha(BASEFILE)==BASESHA


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["fit","generate"])
    fit() if parser.parse_args().stage=="fit" else generate()
