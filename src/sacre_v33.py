"""Post-process v3.1 with causal within-state shrinkage and maximum stability."""
from core import KEY, SEEDS, prepare, mask, cutoff, predict
from sacre_v2 import ordered
from sacre_v3 import deviations, SCALE
import numpy as np
import pandas as pd

NAME='SA-CRE v3.3'

def estimate(raw,t,seeds=SEEDS):
    d=mask(raw,t)
    f=prepare(d,cutoff(t),t)
    p=predict(d,cutoff(t),t,seeds)
    keep=['SA-CRE v3.1','Persistence','SA-CRE v3','Anomaly ridge','v3.1 linear control','v3.1 without GRU']
    parts=[p[p.Model.isin(keep)]]
    h=f.history[-3:]
    stable=np.exp(-np.std(h[:,:,1],axis=0)/SCALE)
    for parent,name in [('SA-CRE v3.1',NAME),('v3.1 without GRU','v3.3 without GRU')]:
        rows=p[p.Model==parent].copy()
        z=rows.pred.to_numpy().reshape(len(seeds),16,2)
        assert np.array_equal(rows.Station_Code.values,np.tile(f.codes.repeat(2),len(seeds)))
        assert (rows.Extrema_Type.values[::2]=='MAX_MIN').all()
        low=z[:,:,0]+.5*deviations(h[:,:,0].mean(0)[None]-z[:,:,0],f.states)
        high=stable*h[-1,:,1]+(1-stable)*z[:,:,1]
        def pair(a,b):
            return ordered(np.stack([a,b],axis=-1)).ravel()
        parts.append(rows.assign(Model=name,pred=pair(low,high)))
        if name==NAME:
            parts.extend([rows.assign(Model='Minimum only',pred=pair(low,z[:,:,1])),
                          rows.assign(Model='Maximum only',pred=pair(z[:,:,0],high))])
    return pd.concat(parts,ignore_index=True)
