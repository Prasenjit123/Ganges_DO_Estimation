"""History-aware, pooled residual model for paired annual dissolved oxygen extrema.

All fitted parameters come from years up to fit_end. To estimate year t we require
water predictors through t and observed station DO through t - 1, never t.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from gru import train, forward

DATA = 'Ganga_River_CPCB_2013_2024.csv'
KEY = ['State', 'Station_Code', 'Year', 'Extrema_Type']
EXTREMA = ['MAX_MIN', 'MIN_MAX']  # minimum DO first, then maximum DO
WATER = ['Temperature', 'pH', 'EC', 'BOD']
SEEDS = tuple(range(1042, 1052))
STATIONS = {'Uttar Pradesh': (1046, 1062, 1067, 1070, 1146),
            'Bihar': (1074, 1818, 2552, 3117, 3118),
            'West Bengal': (1052, 1053, 1054, 1080, 1470, 1472)}
FIRST = 2013
CENTER = np.array([6., 10.])  # fixed mg/L reference levels for two DO inputs
PRIMARY = 'SA-CRE v2'
ORIGINAL = 'Original SA-CRE'


@dataclass
class Fold:
    codes: np.ndarray
    states: np.ndarray
    water: np.ndarray
    history: np.ndarray
    fit_count: int
    target: int


def prepare(raw, fit_end, target):
    """Build a complete annual panel. Only the strictly earlier rows supply DO."""
    if not FIRST < fit_end < target:
        raise ValueError('Expected 2013 < fit_end < target')
    years = np.arange(FIRST, target+1)
    codes = np.array(sorted(c for values in STATIONS.values() for c in values))
    state_map = {c: state for state, codes_ in STATIONS.items() for c in codes_}
    states = np.array([state_map[c] for c in codes])
    rows = raw.Year.between(FIRST, target)
    d = raw.loc[rows, KEY+WATER].copy()
    if d.duplicated(KEY[1:]).any():
        raise ValueError('Duplicate station/year/extremum')
    if not d.State.eq(d.Station_Code.map(state_map)).all():
        raise ValueError('Incorrect state or unknown station')
    index = pd.MultiIndex.from_product([years, codes, EXTREMA],
                                       names=['Year','Station_Code','Extrema_Type'])
    d = d.set_index(index.names)
    if len(d) != len(index) or not index.isin(d.index).all():
        raise ValueError('Expected both extrema at every station for every year')
    d = d.reindex(index)
    d['BOD'] = d.BOD.replace({'BDL': '0'})  # retained substitution from reference run
    x = d[WATER].to_numpy(float).reshape(len(years),len(codes),2,len(WATER))
    if not np.isfinite(x).all() or (x[:, :, :, 2:] < 0).any():
        raise ValueError('Missing or invalid water predictors')
    if (x[:, :, 0] < x[:, :, 1]).any():
        raise ValueError('Predictor minimum exceeds maximum')
    x[:, :, :, 2:] = np.log1p(x[:, :, :, 2:])
    x = x.transpose(0,1,3,2).reshape(len(years),len(codes),-1)
    before = raw.loc[raw.Year.between(FIRST,target-1),list(index.names)+['DO']]
    y = (before.set_index(index.names).reindex(index[:(len(years)-1)*2*len(codes)])
         .DO.to_numpy(float).reshape(len(years)-1,len(codes),2))
    if not np.isfinite(y).all() or (y < 0).any() or (y[...,0] > y[...,1]).any():
        raise ValueError('Missing or invalid historical DO')
    n = fit_end - FIRST
    train_water = x[:n+1]
    q1, median, q3 = np.quantile(train_water,[.25,.5,.75],axis=(0,1))
    scaled = ((x - median) / np.maximum(q3-q1,.05)).clip(-2,2)
    return Fold(codes, states, scaled, y, n, target)


def running_mean(a):
    return np.cumsum(a,axis=0)/np.arange(1,len(a)+1)[:,None,None]


def region(a, states, reducer):
    out = np.empty_like(a)
    for st in np.unique(states):
        mask = states == st
        out[:,mask] = reducer(a[:,mask],axis=1,keepdims=True)
    return out


def prior(fold):
    # Each row for year t is computed from history up to and including t-1.
    last = fold.history
    level = running_mean(last)
    surprise = last - level
    regional_shift = region(surprise, fold.states, np.median)
    base = level.copy()
    base[...,0] += .25*(surprise[...,0]+regional_shift[...,0])
    # Limit the impact of an isolated high or low maximum. Scale = 1 mg/L.
    base[...,1] += .5*np.tanh(surprise[...,1])
    return base


def design(fold, use_water=True):
    x = fold.water if use_water else np.zeros_like(fold.water)
    last = fold.history
    long = running_mean(last)
    local = x[1:] - running_mean(x[:-1])
    paired = last - region(last,fold.states,np.mean)
    id_matrix = np.broadcast_to(np.eye(len(fold.codes)), (len(last),len(fold.codes),len(fold.codes)))
    panel = np.concatenate([last-CENTER,x[1:],x[:-1],id_matrix],axis=-1)
    step = np.concatenate([x[1:],local,long-CENTER,paired],axis=-1)
    # At the initial target (2014), zero-pad the unavailable 2013 history features.
    previous = np.concatenate([np.zeros_like(step[:1]),step[:-1]],axis=0)
    seq = np.stack([previous,step],axis=2)
    return local, panel, seq


def ridge(features, response, penalty):
    n = len(response)
    a = features[:n].reshape(-1, features.shape[-1])
    y = response.reshape(-1,2)
    return np.linalg.solve(a.T@a + penalty*np.eye(a.shape[1]), a.T@y)


def ordered(p):
    """Project onto 0 <= minimum <= maximum in squared-error distance."""
    p = np.asarray(p)
    if not np.isfinite(p).all():
        raise FloatingPointError('A model returned non-finite estimates')
    crossed = p[...,0] > p[...,1]
    return np.maximum(0,np.where(crossed[...,None],p.mean(axis=-1,keepdims=True),p))


def branches(fold, seeds, use_water):
    base = prior(fold)
    n = fold.fit_count
    # Training labels are 2014 ... fit_end, even for the 2024 retrospective run.
    residual = fold.history[1:n+1] - base[:n]
    local, panel, sequence = design(fold,use_water)
    change = local[-1] @ ridge(local,residual,25.)
    level = panel[-1] @ ridge(panel,residual,50.)
    xt = sequence[:n].reshape(-1,2,sequence.shape[-1])
    yt = residual.reshape(-1,2)
    for seed in seeds:
        w = train(xt,yt,seed,width=6,steps=40,lr=.02,l2=.01,delta=1.)
        recurrent = forward(w,sequence[-1])[0]
        yield seed, base[-1], change, level, recurrent


def predict(raw, fit_end, target, seeds=SEEDS):
    """Long-form, target-free estimates. The feature builder never reads target DO."""
    f = prepare(raw,fit_end,target)
    last = f.history[-1]
    start = 2016-FIRST
    if len(f.history) <= start:
        raise ValueError('At least one year from 2016 is needed for historical controls')
    mu = f.history[start:].mean(0)
    keys = pd.DataFrame({'State':np.repeat(f.states,2),'Station_Code':np.repeat(f.codes,2),
                        'Year':target,'Extrema_Type':np.tile(EXTREMA,len(last))})
    out = []
    no_water = {seed:b+(a+p+g)/3 for seed,b,a,p,g in branches(f,seeds,False)}
    for seed,b,a,p,g in branches(f,seeds,True):
        models = {PRIMARY:b+(a+p+g)/3, 'Persistence':last,
                  'Station mean 2016 onward':mu,
                  'Regional mean 2016 onward':region(mu[None],f.states,np.mean)[0],
                  'Full station mean':f.history.mean(0),
                  'Half last half mean':.5*(last+f.history.mean(0)),
                  'History prior':b,'No water predictors':no_water[seed],
                  'No GRU':b+(a+p)/2, 'Anomaly ridge':b+a, 'Panel ridge':b+p,
                  'GRU only':b+g}
        for name, arr in models.items():
            out.append(keys.assign(Model=name,Seed=seed,pred=ordered(arr).ravel()))
    return pd.concat(out,ignore_index=True)
