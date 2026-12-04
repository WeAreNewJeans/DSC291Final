"""Training-only feature experiments; never opens supplied test labels."""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits
threadpool_limits(4)

def features(x):
    x = x.astype(np.float32)
    base = x[:,:800].mean(1)
    noise = x[:,:800].std(1)
    z = x - base[:,None]
    amp = np.maximum(z[:,1150:1450].mean(1), 1)
    norm = z / amp[:,None]
    smooth = uniform_filter1d(norm, size=10, axis=1)
    cross = np.column_stack([np.argmax(smooth[:,800:1300] > q, axis=1)+800 for q in [.05,.1,.2,.3,.5,.7,.8,.9,.95]])
    aligned = np.column_stack([smooth[np.arange(len(x)),np.clip(cross[:,4]+offset,0,3799)] for offset in range(-120,201,4)])
    derived = []
    for w in [5,10,20,40,80]:
        d = smooth[:,w:] - smooth[:,:-w]
        rise = d[:,800:1300]
        derived.extend([rise.max(1),np.std(rise,1),np.sum(rise**2,1)])
    shape = norm[:,800:1400].reshape(len(x),150,4).mean(2)
    coarse = norm.reshape(len(x),76,50).mean(2)
    rawcoarse = z.reshape(len(x),76,50).mean(2)
    scalar = np.column_stack([base,noise,np.log(amp),amp/1000,
                             x[:,:400].mean(1)-x[:,400:800].mean(1),
                             noise/amp, np.max(z,1)/amp])
    baseline = x[:,:800] - base[:,None]
    noise_features = []
    for lag in [1,2,4,8,16,32,64,128]:
        noise_features.append(np.mean(baseline[:,lag:]*baseline[:,:-lag],axis=1)/np.maximum(noise**2,.01))
    spectrum = np.abs(np.fft.rfft(baseline,axis=1))**2
    for lo,hi in [(1,5),(5,20),(20,50),(50,100),(100,200),(200,401)]:
        noise_features.append(spectrum[:,lo:hi].sum(1)/np.maximum(spectrum[:,1:].sum(1),1))
    noise_features.extend([np.quantile(baseline,.1,axis=1)/noise, np.quantile(baseline,.9,axis=1)/noise])
    f = np.column_stack([scalar, (cross-1000)/100, shape,aligned,coarse,*derived,*noise_features]).astype('float32')
    return f, amp, rawcoarse

if __name__ == '__main__':
    x=np.load('train_waveform_small.npy'); e=np.load('train_energy.npy'); y=np.load('train_label.npy')
    sp=np.load('initial_split.npz'); a,b=sp['train'],sp['validation']
    f,amp,raw=features(x)
    # Preserve the original 338-feature baseline experiments. The later gate
    # experiments use all 354 features and write train_features_v2.npz.
    f=f[:,:338]
    np.savez('tmp/train_features.npz',features=f,amp=amp,raw=raw)
    print('features',f.shape,flush=True)
    s=StandardScaler().fit(f[a]); m=LogisticRegression(C=.1,max_iter=2000).fit(s.transform(f[a]),y[a]); print('logistic',roc_auc_score(y[b],m.predict_proba(s.transform(f[b]))[:,1]),flush=True)
    for leaves in [7,15,31]:
        c=HistGradientBoostingClassifier(max_iter=250,learning_rate=.06,max_leaf_nodes=leaves,l2_regularization=5,early_stopping=False,random_state=291).fit(f[a],y[a])
        print('HGB classifier',leaves,roc_auc_score(y[b],c.predict_proba(f[b])[:,1]),flush=True)
    for mode in ['energy','gain']:
        for leaves in [7,15,31]:
            target=e if mode=='energy' else e/amp
            r=HistGradientBoostingRegressor(max_iter=350,learning_rate=.06,max_leaf_nodes=leaves,l2_regularization=1,min_samples_leaf=15,early_stopping=False,random_state=291).fit(f[a],target[a])
            p=r.predict(f[b])*(amp[b] if mode=='gain' else 1)
            err=p-e[b]
            print('HGB regression',mode,leaves,mean_squared_error(e[b],p)**.5,'MAE',np.abs(err).mean(),'worst',np.quantile(abs(err),[.99,1]),flush=True)
