"""Leakage-free refits of the currently submitted v2 models."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def energy_fit(f,amp,e,low,a,b):
    noise=list(map(int,np.r_[0:2,338:354,354:464]));short=list(map(int,np.r_[0:2,338:354]))
    svm=make_pipeline(StandardScaler(),SVC(C=1,gamma='scale',class_weight='balanced',probability=True,random_state=291)).fit(f[a][:,noise],low[a])
    gate=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=7,min_samples_leaf=3,learning_rate=.06,l2_regularization=1,early_stopping=False,random_state=291).fit(f[a][:,short],low[a])
    pg=(svm.predict_proba(f[b][:,noise])[:,1]+gate.predict_proba(f[b][:,short])[:,1])/2
    pp=[];experts=[]
    for regime in [False,True]:
        ix=a[low[a]==regime]
        reg=HistGradientBoostingRegressor(max_iter=250 if regime else 500,max_leaf_nodes=15,min_samples_leaf=5,learning_rate=.06,l2_regularization=.01,early_stopping=False,random_state=291).fit(f[ix,:354],e[ix]/amp[ix],sample_weight=(amp[ix]/np.median(amp[ix]))**2)
        pp.append(reg.predict(f[b,:354])*amp[b]);experts.append(reg)
    p=np.where(pg>.5,pp[1],pp[0])
    return p,pg,pp,{'svm':svm,'gate':gate,'experts':experts,'noise_columns':noise,'short_columns':short}

def metrics(truth,pred):
    r=np.asarray(pred)-truth
    return {'rmse_keV':float(np.sqrt(np.mean(r*r))),'mae_keV':float(abs(r).mean()),'bias_keV':float(r.mean()),'max_error_keV':float(abs(r).max()),'above_100_keV':int(sum(abs(r)>100))}
