"""Station-safe features and training-only transforms. No DO imputation."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
KEY = ['Station_Code','Year','Extrema_Type']
STATES = ['Uttar Pradesh','Bihar','West Bengal']
BASE = ['Temperature','pH','EC','BOD','TC']

def read_data(path, cfg, hide_test=True):
    d = pd.read_csv(path, dtype={'BOD':str})
    if d.duplicated(KEY).any(): raise ValueError('Duplicate station-year-category')
    if not set(d.Extrema_Type)=={'MIN_MAX','MAX_MIN'}: raise ValueError('Unexpected extrema categories')
    if d.groupby('Station_Code').State.nunique().max()!=1: raise ValueError('Station changes state')
    d = d.loc[~d.Station_Code.isin(cfg.get('excluded_stations',[]))].copy()
    # The test outcome is masked immediately; development receives covariates only.
    if hide_test: d.loc[d.Year>=cfg['test_year'],'DO']=np.nan
    for col in BASE:
        if col=='BOD': d[col]=d[col].replace({'BDL':str(cfg['bdl_value'])})
        d[col]=pd.to_numeric(d[col],errors='raise')
    if not np.isfinite(d[BASE].to_numpy()).all(): raise ValueError('Missing predictor; do not impute silently')
    if not np.isfinite(d.loc[d.Year<cfg['test_year'],'DO']).all(): raise ValueError('Missing development DO')
    return d.sort_values(KEY).reset_index(drop=True)

def source_features(d,cfg):
    p=cfg['predictors']
    if cfg['representation']=='inverse': return d[KEY+p].copy(),p
    if cfg['representation']!='joint': raise ValueError('Unknown representation')
    # Both predictor extrema available for either target; explicit category flag.
    w=d.pivot(index=['Station_Code','Year'],columns='Extrema_Type',values=p)
    w.columns=[f'{a}_{b}' for a,b in w.columns]; w=w.reset_index()
    q=d[KEY].merge(w,on=['Station_Code','Year'],validate='many_to_one')
    q['target_min']=(q.Extrema_Type=='MAX_MIN').astype(float)
    return q,[c for c in q if c not in KEY]

def fold(d,cfg,end,years):
    """Fit on source years <= end; target years are consecutive and station/category specific."""
    if end>=cfg['test_year']: raise ValueError('Training cannot include test year')
    f,cols=source_features(d,cfg); values=f[cols].to_numpy(float)
    mask=(f.Year<=end)&(f.Year>=cfg['train_start']); train=values[mask]
    q1,q3=np.quantile(train,[.25,.75],axis=0); low=q1-1.5*(q3-q1); high=q3+1.5*(q3-q1); med=np.median(train,axis=0)
    if cfg['iqr_replace']:
        replace=(values<low)|(values>high)
        if 'target_min' in cols: replace[:,cols.index('target_min')]=False
        values=np.where(replace,med,values)
    sx=MinMaxScaler().fit(values[mask]); values=sx.transform(values)
    lookup={tuple(k):v for k,v in zip(f[KEY].itertuples(index=False,name=None),values)}
    n=cfg['sequence_length']; records=[]; xx=[]
    for row in d.itertuples(index=False):
        if row.Year not in years or row.Year<cfg.get('min_target_year',cfg['train_start']): continue
        keys=[(row.Station_Code,t,row.Extrema_Type) for t in range(row.Year-n+1,row.Year+1)]
        if keys[0][1]<cfg['train_start'] or not all(k in lookup for k in keys): continue
        xx.append(np.stack([lookup[k] for k in keys])); records.append((row.Station_Code,row.Year,row.Extrema_Type,row.DO))
    meta=pd.DataFrame(records,columns=KEY+['DO']); X=np.asarray(xx,dtype=np.float32)
    if len(meta)==0: raise ValueError('No eligible sequences')
    tr=meta.Year<=end
    if not tr.any(): raise ValueError('No training sequences')
    sy=MinMaxScaler().fit(meta.loc[tr,['DO']].to_numpy())
    return X,meta,sy,{'columns':cols,'lower':low.tolist(),'upper':high.tolist(),'median':med.tolist(),'scaler_min':sx.data_min_.tolist(),'scaler_max':sx.data_max_.tolist()}
