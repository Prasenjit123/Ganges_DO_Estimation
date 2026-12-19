import pandas as pd
import numpy as np
from sacre_v33 import NAME,estimate
from core import load,KEY
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'results'
d=pd.read_csv(out/'scored.csv')
keys=KEY+['Seed','Model']
a=pd.read_csv(root/'reference'/'reference.csv')
b=d[d.Model=='SA-CRE v3.1']
z=a.merge(b,on=keys,validate='one_to_one')
assert len(z)==len(a)==len(b)==2560
for c in ['pred','DO']:
    err=(z[c+'_x']-z[c+'_y']).abs().max()
    print(c,'maximum archive discrepancy',err)
    assert err<1e-9
w=d.pivot(index=['Year','Station_Code','Seed','Model'],columns='Endpoint',values='pred')
assert (w.Minimum>=0).all() and (w.Minimum<=w.Maximum).all()
print('Physical ordering passed')
raw,_=load()
for year in range(2017,2025):
    r=raw[raw.Year<=year].copy()
    r.loc[r.Year==year,'DO']=np.nan
    test=estimate(r.sample(frac=1,random_state=year),year,(1042,))
    v=d.query('Year==@year and Seed==1042 and Model==@NAME')
    np.testing.assert_allclose(test[test.Model==NAME].sort_values(KEY).pred,v.sort_values(KEY).pred,atol=1e-9,rtol=0)
print('No target DO or future records needed for any fold, seed 1042')
m=d[d.Model.isin([NAME,'SA-CRE v3.1'])]
scores=[]
for period,lo in [('2017-24',2017),('2023-24',2023),('2024',2024)]:
    for omit in sorted(m.Station_Code.unique()):
        q=m[(m.Year>=lo)&(m.Station_Code!=omit)]
        rmse=q.groupby(['Model','Seed']).MSE.mean().pow(.5).groupby(level=0).mean()
        scores.append([period,omit,rmse['SA-CRE v3.1']-rmse[NAME]])
s=pd.DataFrame(scores,columns=['Period','Omitted','RMSE_gain'])
s.to_csv(out/'omit_station.csv',index=False)
print('Scoring omission gains',s.groupby('Period').RMSE_gain.agg(['min','max']))
