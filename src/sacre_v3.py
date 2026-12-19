"""State means and station departures for annual DO estimation.

The model specification is fixed. Target DO is never read by the feature builder.
Here every annual fit uses data through the preceding year.
"""
from dataclasses import replace
import numpy as np
import pandas as pd
import sacre_v2 as v2
from sacre_v2 import (DATA, KEY, EXTREMA, STATIONS, SEEDS, ORIGINAL,
                      prepare, region, ordered, prior, running_mean)

PRIMARY = 'SA-CRE v3'
V2 = v2.PRIMARY
SCALE = .20  # mg/L, development choice for the recent stability weight


def deviations(values, states):
    return values - region(values,states,np.mean)


def retention(history, states):
    """Causal shrinkage of the site component. Row j uses history through j only."""
    d = deviations(history,states)
    weight = np.ones_like(d)
    for state in np.unique(states):
        ix = states == state
        group = d[:,ix]
        # Estimate an AR(1) coefficient across within-state deviations per extremum.
        cross = np.cumsum((group[1:]*group[:-1]).sum(axis=1),axis=0)
        squares = np.cumsum((group[:-1]**2).sum(axis=1),axis=0)
        slope = (cross/(squares+1.e-6)).clip(0.,1.)
        weight[1:,ix] = .5*(1.+slope[:,None,:])
    return weight


def correct(x, response, penalty):
    """Ridge with no intercept. The response length sets the fitting cutoff."""
    n = len(response)
    f = x[:n].reshape(-1,x.shape[-1])
    a = f.T@f + penalty*np.eye(f.shape[1])
    return x[-1]@np.linalg.solve(a,f.T@response.reshape(-1,response.shape[-1]))


def components(f, shrink=True):
    """Estimate each state level and the zero-mean local departures."""
    n, states, x = f.fit_count, f.states, f.water
    y = f.history[1:n+1]
    b = prior(f)
    state_y = region(y,states,np.mean)
    state_b = region(b,states,np.mean)
    median_water = region(x[1:],states,np.median)
    water_change = region(x[1:]-x[:-1],states,np.mean)
    # State rows repeat by station, so each year gives the three states weights 5,5,6.
    low = 6. + correct(median_water,state_y[...,:1]-6.,50.)
    high = state_b[-1,:,1:] + correct(
        water_change,state_y[...,1:]-state_b[:n,:,1:],10.)
    state_linear = np.column_stack([low,high])
    local = deviations(b,states)
    if shrink:
        local *= retention(f.history,states)
    # Bound leverage of extreme historical chemistry, then re-centre predictions.
    contrast = np.tanh(deviations(x[:-1],states))
    residual = y-state_y-local[:n]
    station = local[-1] + correct(contrast,residual,25.)
    return state_linear, deviations(station[None],states)[0]


def combine(f, state_linear, station, recurrent, backup, stable=True):
    """Mix shared estimates, add the station departure and apply recent stability."""
    state = state_linear
    if recurrent is not None:
        state = (state_linear+region(recurrent,f.states,np.mean))*.5
    p = state+station
    if stable:
        w = np.exp(-np.std(f.history[-3:],axis=0,ddof=0)/SCALE)
        recent = .5*(f.history[-1]+backup)
        p = (1.-w)*p+w*recent
    return ordered(p)


def predict(raw, fit_end, target, seeds=SEEDS):
    """Return aligned predictions for all stations, extrema, seeds and controls."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Use one or more unique seeds')
    f = prepare(raw,fit_end,target)
    p = v2.predict(raw,fit_end,target,seeds)
    keys = p[p.Model==V2].copy()
    def branch(name):
        table = p[p.Model==name]
        if not table[KEY+['Seed']].reset_index(drop=True).equals(
            keys[KEY+['Seed']].reset_index(drop=True)):
            raise ValueError('Inconsistent seed or station order')
        return table.pred.to_numpy().reshape(len(seeds),len(f.codes),2)

    state, station = components(f)
    gru = branch('GRU only')
    backup = branch(V2)
    full = combine(f,state,station,gru,backup)
    # No GRU removes it from BOTH the state mean and the short-term backup.
    no_gru = combine(f,state,station,None,branch('No GRU'))
    # No water also refits the recurrent correction with zero water channels.
    zeros = replace(f,water=np.zeros_like(f.water))
    empty_state, empty_site = components(zeros)
    gruz = np.stack([ordered(b+g) for _,b,a,h,g in v2.branches(zeros,seeds,False)])
    # Zero water makes the direct minimum ridge equal its 6 mg/L centre.
    # Substitute the historical state prior there as a stronger history control.
    empty_state[:,0] = region(prior(f),f.states,np.mean)[-1,:,0]
    dry = combine(zeros,empty_state,empty_site,gruz,branch('No water predictors'))
    # Remove all cross-site adjustment from the final estimate, retaining state means.
    state_only = region(full,f.states,np.mean)
    variants = {PRIMARY:full,
                'v3 without GRU':no_gru,
                'v3 without water':dry,
                'v3 state means only':state_only,
                'v3 without shrinkage':combine(f,state,components(f,False)[1],gru,backup),
                'v3 without stability':combine(f,state,station,gru,backup,False),
                'v3 without state ridge':combine(f,region(gru,f.states,np.mean),station,None,backup)}
    rows = [p]
    for name,arr in variants.items():
        rows.append(keys.assign(Model=name,pred=arr.reshape(-1)))
    return pd.concat(rows,ignore_index=True)
