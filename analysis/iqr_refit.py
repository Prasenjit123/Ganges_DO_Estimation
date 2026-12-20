"""Additional retrospective sensitivity only. Retain the archived model for primary results."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(sys.argv[1]).resolve()
here=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from core import load, mask, cutoff, KEY
from sacre_v33 import estimate, NAME
raw=load()[0]
ref=pd.read_csv(root/'results/scored.csv')
ref=ref[ref.Model==NAME]
bdl=raw.BOD.eq(0)
assert bdl.sum()==1
pred=[]
crossings=[]
for year in range(2017,2025):
    z=mask(raw,year)
    for state in z.State.unique():
        subset=z.State.eq(state)
        for x in ['Temperature','pH','EC','BOD']:
            ok=subset&(~bdl.loc[z.index] if x=='BOD' else True)
            train=z.loc[ok&z.Year.le(cutoff(year)),x]
            a,b=train.quantile([.25,.75])
            lo=a-1.5*(b-a)
            hi=b+1.5*(b-a)
            # Diagnose reversals from the older replacement rule, then use monotone clipping.
            w=z.loc[subset,['Station_Code','Year','Extrema_Type',x]].copy()
            w.loc[ok.loc[w.index]&~w[x].between(lo,hi),x]=train[train.between(lo,hi)].mean()
            wide=w.pivot(index=['Station_Code','Year'],columns='Extrema_Type',values=x)
            for code,yr in wide.index[wide.MIN_MAX>wide.MAX_MIN]:
                crossings.append([year,state,code,yr,x])
            z.loc[ok,x]=z.loc[ok,x].clip(lo,hi)
    assert z.loc[z.Year.eq(year),'DO'].isna().all()
    r=estimate(z,year)
    pred.append(r.loc[r.Model.eq(NAME),KEY+['Seed','pred']])
pd.DataFrame(crossings,columns=['Target_year','State','Station_Code','Source_year','Variable']).to_csv(here/'iqr_crossings.csv',index=False)
x=pd.concat(pred).merge(ref[KEY+['Seed','DO','Endpoint','pred']],on=KEY+['Seed'],validate='one_to_one',suffixes=('_clipped','_original'))
assert len(x)==2560
x.to_csv(here/'iqr_refit_predictions.csv',index=False)
rows=[]
for a in [2017,2023,2024]:
    for ep in ['Both','Minimum','Maximum']:
        g=x[(x.Year>=a)&((ep=='Both')|(x.Endpoint==ep))]
        for tag in ['original','clipped']:
            err=g['pred_'+tag]-g.DO
            rows.append([a,ep,tag,np.sqrt(err.pow(2).groupby(g.Seed).mean()).mean(),err.abs().mean()])
t=pd.DataFrame(rows,columns=['Start','Endpoint','Inputs','RMSE','MAE'])
t.to_csv(here/'iqr_refit_summary.csv',index=False)
print(t.to_string(index=False))
