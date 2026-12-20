"""Run with Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0.
Usage: python diagnostics.py /path/to/Ganges_DO_Estimation
Read-only input. Use archived commit 902929f77fa535296b7c4027b7770e42571f946d.
Writes CSV summaries next to this script. Does not select or modify v3.3.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/'src'))
out=Path(__file__).resolve().parent
from core import load,mask,prepare,KEY,SEEDS
import sacre_v2 as v2
from sacre_v3 import deviations, retention
from gru import train,forward

raw=load()[0]
df=pd.read_csv(root/'results/scored.csv')
name='SA-CRE v3.3'
d=df[df.Model==name].sort_values(['Seed','Year','Station_Code','Extrema_Type']).copy()
f=prepare(mask(raw,2024),2022,2024)
x,h,n=f.water,f.history,f.fit_count
assert n==9
# Each row j is indexed by target year 2014+j. Features are causal in DO.
R=lambda a:v2.region(a,f.states,np.mean)
C=lambda a:deviations(a,f.states)
P=v2.ordered
b=v2.prior(f)
Y=h[1:n+1]
err=Y-b[:n]
chg,panel,seq=v2.design(f)
def fit(X,y,penalty):
    a=X[:n].reshape(-1,X.shape[-1])
    return X@np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@y.reshape(-1,y.shape[-1]))
L=fit(chg,err,25)
A=fit(panel,err,50)
reg=6+fit(v2.region(x[1:],f.states,np.median),R(Y)[...,:1]-6,50)
local=C(b)*retention(h,f.states)
site=C(local+fit(np.tanh(C(x[:-1])),Y-R(Y)-local[:n],25))
sig=np.stack([h[max(0,i-2):i+1].std(0) for i in range(len(h))])
w=np.exp(-sig/.2)
mh=v2.running_mean(h[...,1:])
delta=h[...,1:]-mh
base=mh+delta*np.exp(-.5*delta**2)
res=Y[...,1:]-base[:n]
change=x[1:]-np.stack([np.median(x[:i],axis=0) for i in range(1,len(x))])
high=base+.5*(fit(np.concatenate([change,C(x[:-1])],axis=-1),res,25)+fit(np.tanh(change),res,25))
regtop=R(b)[...,1:]+fit(R(x[1:]-x[:-1]),R(Y)[...,1:]-R(b)[:n,...,1:],10)
regall=np.concatenate([reg,regtop],axis=2)
recent=np.stack([h[max(0,i-2):i+1].mean(0) for i in range(len(h))])
est=[]
for seed in SEEDS:
    net=train(seq[:n].reshape(-1,2,seq.shape[-1]),err.reshape(-1,2),seed)
    g=forward(net,seq.reshape(-1,2,seq.shape[-1]))[0].reshape(h.shape)
    backup=P(b+(L+A+g)/3)
    state=.5*(regall+R(P(b+g)))
    v3=P((1-w)*(state+site)+w*(h+backup)/2)
    parent=P(np.concatenate([.5*(v3[...,:1]+h[...,:1]),high],axis=-1))
    result=parent.copy()
    result[...,0]+=.5*C(recent-parent)[...,0]
    result[...,1]=(w*h+(1-w)*parent)[...,1]
    est.append(P(result)[3:])
est=np.array(est)
# Inference self-check at both target years against the archived run.
assert est.shape==(10,8,16,2)
archive=d.pred.to_numpy().reshape(est.shape)
np.testing.assert_allclose(est[:,6:],archive[:,6:],rtol=0,atol=1e-10)
print('2023-24 maximum discrepancy',abs(est[:,6:]-archive[:,6:]).max())
d['fitted2022']=est.ravel()
d[['Seed']+KEY+['DO','fitted2022','pred']].to_csv(out/'fixed_fit.csv',index=False)
truth=d.DO.to_numpy().reshape(est.shape)
v3=df[df.Model=='SA-CRE v3'].sort_values(['Seed','Year','Station_Code','Extrema_Type']).pred.to_numpy().reshape(est.shape)
past=h[3:]
# Two transparent, untuned lag-only controls and a post hoc equal blend.
controls={'v33':archive,'v3':v3,'blend':(v3+archive)/2,'last':past,'recent':recent[3:],
          'half_recent':(recent[3:]+past)/2,'station_mean':v2.running_mean(h)[3:]}
rows=[]
for group,sl in [('Apparent 2017-22',slice(0,6)),('Rolling 2017-22',slice(0,6)),('2023',slice(6,7)),('2024',slice(7,8)),('2023-24',slice(6,8)),('2017-24',slice(0,8))]:
    for key,val in ({'v33':est} if group.startswith('Apparent') else controls).items():
        e=(val-truth)[:,sl]
        for ep,z in zip(['Both','Minimum','Maximum'],[e,e[...,0],e[...,1]]):
            a=z.reshape(len(SEEDS),-1)
            rows.append([group,key,ep,a.shape[1],np.sqrt(np.mean(a*a,1)).mean(),abs(a).mean(),a.mean()])
tab=pd.DataFrame(rows,columns=['Period','Model','Endpoint','N','RMSE','MAE','Bias'])
tab.to_csv(out/'diagnostics.csv',index=False)
print(tab[tab.Endpoint=='Both'].round(5).to_string(index=False))
# Partition SSE and audit individual gains after averaging losses across seeds.
ix=['Year','State','Station_Code','Endpoint']
e=df[df.Model.isin([name,'Persistence'])].groupby(ix+['Model']).MSE.mean().unstack()
e['gain']=e.Persistence-e[name]
e.to_csv(out/'gain.csv')
for t in [2017,2023,2024]:
    u=e[e.index.get_level_values(0)>=t]
    print(t,u.groupby('Endpoint').sum(),u.groupby('State').sum())
    print(u.nlargest(3,'gain').round(3))
print(e.nsmallest(4,'gain'))
# Influence check, scoring only. No station is dropped during estimation.
rows=[]
for year in [2017,2023,2024]:
    for code in [0]+list(f.codes):
        z=df[(df.Year>=year)&(df.Station_Code!=code)]
        for model in [name,'Persistence']:
            rows.append([year,code,model,z[z.Model==model].groupby('Seed').MSE.mean().pow(.5).mean()])
pd.DataFrame(rows,columns=['Start','Omit_0_means_none','Model','RMSE']).to_csv(out/'influence.csv',index=False)
# Additional fixed comparators. These are not part of the 96-test family.
from sklearn.ensemble import RandomForestRegressor
extra=[]
for t in range(2017,2025):
    fold=prepare(mask(raw,t),min(t-1,2022),t)
    H,X,N=fold.history,fold.water,fold.fit_count
    XH=np.concatenate([H,v2.running_mean(H)],axis=-1)
    XF=np.concatenate([XH,X[1:],X[:-1]],axis=-1)
    truth_t=truth[0,t-2017]
    for key,feat in [('RF_history',XH),('RF_water',XF)]:
        for seed in SEEDS:
            rf=RandomForestRegressor(n_estimators=200,min_samples_leaf=4,random_state=seed,n_jobs=1)
            rf.fit(feat[:N].reshape(N*16,-1),H[1:N+1].reshape(-1,2))
            pred=rf.predict(feat[-1])
            for s,c in enumerate(fold.codes):
                for j,endpoint in enumerate(['Minimum','Maximum']):
                    extra.append([t,c,endpoint,key,seed,truth_t[s,j],pred[s,j]])
rf=pd.DataFrame(extra,columns=['Year','Station_Code','Endpoint','Model','Seed','DO','pred'])
rf['sq']=(rf.pred-rf.DO)**2
rf['ae']=(rf.pred-rf.DO).abs()
rf.to_csv(out/'forest.csv',index=False)
for lo,hi in [(2017,2022),(2017,2024),(2023,2024)]:
    g=rf[rf.Year.between(lo,hi)].groupby(['Model','Seed'])[['sq','ae']].mean()
    g.sq=g.sq**.5
    print(lo,hi,g.groupby(level=0).mean())
