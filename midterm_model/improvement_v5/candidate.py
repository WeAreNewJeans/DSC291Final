"""Frozen candidate primitives: physical multi-calibration + noise consensus."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from improvement_v5.dsp import encode
from improvement_v2.features_v3 import encode_many
from improvement_v4.robust_features import encode as robust_encode
from improvement_v5.experiments import NOISE

def transform(raw):
    old,amp,_=encode_many(raw,batch_size=250)
    A,F,an,_=encode(raw)
    robust,_=robust_encode(raw)
    Q=np.maximum(A[:,an.index('pz_7500_constant_after80')],1)
    X=np.column_stack([old[:,NOISE],F]);J=np.column_stack([X,robust])
    return {'old':old,'amp':amp,'Q':Q,'X':X,'J':J}

def fit(e,Q,X,J,old,seed=291,svm=None):
    cluster=KMeans(4,n_init=10,random_state=seed).fit(np.log(e/Q)[:,None]);labels=cluster.labels_
    gate=LGBMClassifier(n_estimators=400,num_leaves=7,min_child_samples=8,learning_rate=.04,reg_lambda=5,n_jobs=4,random_state=seed,deterministic=True,force_col_wise=True,verbosity=-1).fit(J,labels)
    experts=[]
    for c in range(4):
        ix=labels==c
        m=HistGradientBoostingRegressor(max_iter=250,max_leaf_nodes=7,min_samples_leaf=5,learning_rate=.06,l2_regularization=.1,early_stopping=False,random_state=seed).fit(X[ix],e[ix]/Q[ix],sample_weight=(Q[ix]/np.median(Q[ix]))**2)
        experts.append(m)
    if svm is None:
        svm=make_pipeline(StandardScaler(),SVC(C=1,class_weight='balanced',probability=True,random_state=seed)).fit(old[:,NOISE],e/np.maximum(old[:,3]*1000,1)>.8)
    return {'clusters':cluster,'gate':gate,'experts':experts,'svm':svm,'seed':seed}

def predict(model,Q,X,J,old):
    pp=model['gate'].predict_proba(J);rare=int(np.argmax(model['clusters'].cluster_centers_[:,0]));others=np.array([i for i in range(4) if i!=rare])
    pieces=np.column_stack([ex.predict(X)*Q for ex in model['experts']])
    noise=model['svm'].predict_proba(old[:,NOISE])[:,1]
    probability=(noise+pp[:,rare])/2
    main=pieces[np.arange(len(Q)),others[np.argmax(pp[:,others],axis=1)]]
    return np.where(probability>.5,pieces[:,rare],main),probability
