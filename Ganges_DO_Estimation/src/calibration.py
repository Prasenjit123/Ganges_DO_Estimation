"""Forward-only affine and station calibration on distinct OOF observations."""
import itertools
import numpy as np
import pandas as pd
from .data import KEY

def rules(cfg):
    return [dict(bias=b,slope=m,penalty=l,kappa=k) for b,(m,l),k in itertools.product(cfg['bias_grid'],cfg['slope_grid'],cfg['station_grid'])]

def identity(): return dict(bias=0.,slope='identity',penalty=0.,kappa=None)

def mean_predictions(frame):
    if frame.empty: raise ValueError('Empty OOF history')
    return frame.groupby(KEY,as_index=False).agg(DO=('DO','first'),pred=('pred','mean'))

def fit(history,rule):
    h=mean_predictions(history); params={}; station={}; cv=[]
    for cat,g in h.groupby('Extrema_Type'):
        p=g.pred.to_numpy(); r=g.DO.to_numpy()-p; mu=p.mean(); rm=r.mean()
        cov=np.mean((p-mu)*(r-rm)); var=np.mean((p-mu)**2)
        slope=1+cov/(var+rule['penalty']) if var+rule['penalty']>0 else 1.
        cv.append((len(g),cov,var)); params[cat]=[float(mu),float(rule['bias']*rm),float(slope if rule['slope']!='identity' else 1.)]
    if rule['slope']=='shared':
        n=sum(x[0] for x in cv); c=sum(x[0]*x[1] for x in cv)/n; v=sum(x[0]*x[2] for x in cv)/n
        for val in params.values(): val[2]=float(1+c/(v+rule['penalty']) if v+rule['penalty']>0 else 1.)
    k=rule['kappa']
    if k is not None:
        a=apply(h,{'category':params,'station':{}}); h['resid']=h.DO-a
        regional=h.groupby('Extrema_Type').resid.mean()
        for (s,c),g in h.groupby(['Station_Code','Extrema_Type']):
            station[f'{s}|{c}']=float(len(g)/(len(g)+k)*(g.resid.mean()-regional[c]))
    return {'category':params,'station':station}

def apply(frame,coef):
    a=[]
    for r in frame.itertuples(index=False):
        mu,b,slope=coef['category'].get(r.Extrema_Type,[0.,0.,1.])
        a.append(r.pred+b+(slope-1)*(r.pred-mu)+coef['station'].get(f'{r.Station_Code}|{r.Extrema_Type}',0.))
    return np.array(a)

def forward_predictions(oof,rule):
    out=[]
    for y in sorted(oof.Year.unique())[1:]:
        past=oof[oof.Year<y]; current=oof[oof.Year==y].copy(); current['pred']=apply(current,fit(past,rule)); out.append(current)
    if not out: raise ValueError('Calibration needs >=2 OOF years')
    return pd.concat(out,ignore_index=True)

def score(oof,rule):
    d=forward_predictions(oof,rule); d['sq']=(d.DO-d.pred)**2
    return float(d.groupby('Year').sq.mean().mean())

def choose(oof,candidates):
    scores=[score(oof,r) for r in candidates]; i=int(np.argmin(scores)); return candidates[i],scores
