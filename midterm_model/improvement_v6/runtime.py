"""Raw-waveform feature views and frozen v6 inference; no energy model loaded."""
import numpy as np
from improvement_v3.features import encode as old_encode
from improvement_v4.robust_features import encode as robust_encode
from improvement_v6.features import encode as new_encode

def transform(raw):
    old,_,_,_=old_encode(raw,batch_size=200)
    new,_,names=new_encode(raw)
    compact=[i for i,n in enumerate(names) if not(n.startswith('current_fine_') or n.startswith('current_quantile_offsets_'))]
    robust,_=robust_encode(raw)
    return {'v3':old,'hgb_physical':np.column_stack([old[:,:354],new[:,compact],robust]),
            'lgbm_extended':np.column_stack([old,new[:,compact]])}

def predict_reference(payload,views,baseline_score):
    weights=payload['weights'];p=weights['v3']*baseline_score
    for family,m in payload['models'].items():p=p+weights[family]*m.predict_proba(views[family])[:,1]
    return p
