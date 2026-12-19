"""Exploratory endpoint-specific model after retrospective assessment of v3."""
import numpy as np
import pandas as pd
import sacre_v3 as v3
from sacre_v3 import DATA, KEY, EXTREMA, STATIONS, SEEDS, ORIGINAL, V2, prepare, ordered, deviations, correct
from sacre_v2 import running_mean

PRIMARY = 'SA-CRE v3.1'
V3 = v3.PRIMARY


def robust_maximum(f):
    """Learn corrections to a robust reference for the annual maximum in mg/L."""
    n = f.fit_count
    hist = f.history[...,1:]
    mu = running_mean(hist)
    d = hist-mu
    # Gaussian downweighting of last year's departure, with bandwidth 1 mg/L.
    base = mu+d*np.exp(-.5*d**2)
    errors = hist[1:n+1]-base[:n]
    x = f.water
    med = np.stack([np.median(x[:j],axis=0) for j in range(1,len(x))])
    change = x[1:]-med
    contrast = deviations(x[:-1],f.states)
    multivariate = correct(np.concatenate([change,contrast],axis=2),errors,25.)
    bounded = correct(np.tanh(change),errors,25.)
    return base[-1],multivariate,bounded


def predict(raw, fit_end, target, seeds=SEEDS):
    """Compare both revisions and their controls on the same masked inputs."""
    seeds = tuple(seeds)
    f = prepare(raw,fit_end,target)
    p = v3.predict(raw,fit_end,target,seeds)
    keys = p[p.Model==V3].copy()
    def get(name):
        part = p[p.Model==name]
        if not part[KEY+['Seed']].reset_index(drop=True).equals(
            keys[KEY+['Seed']].reset_index(drop=True)):
            raise ValueError('Model row alignment error')
        return part.pred.to_numpy().reshape(len(seeds),len(f.codes),2)

    previous = f.history[-1,:,:1]
    base,wide,bounded = robust_maximum(f)
    high = base+.5*(wide+bounded)
    def pair(low,upper=high):
        return ordered(np.concatenate([low,np.broadcast_to(upper,low.shape)],axis=2))

    low = .5*(get(V3)[...,:1]+previous)
    variants = {
        PRIMARY:pair(low),
        'v3.1 without GRU':pair(.5*(get('v3 without GRU')[...,:1]+previous)),
        'v3.1 without water':pair(.5*(get('v3 without water')[...,:1]+previous),base),
        'v3.1 without persistence blend':pair(get(V3)[...,:1]),
        'v3.1 without maximum correction':pair(low,base),
        'v3.1 linear control':pair(.5*(get('Anomaly ridge')[...,:1]+previous)),
    }
    return pd.concat([p]+[keys.assign(Model=name,pred=z.reshape(-1))
                           for name,z in variants.items()],ignore_index=True)
