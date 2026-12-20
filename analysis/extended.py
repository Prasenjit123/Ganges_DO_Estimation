"""Post hoc diagnostics for the annual Ganges DO study. No model selection."""
from pathlib import Path
import itertools, sys
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
root=Path(sys.argv[1])
here=Path(__file__).resolve().parent
def save(data,name):
    data.to_csv(here/(name+'.csv'),index=False)
v='SA-CRE v3.3'
p='Persistence'
states=['Uttar Pradesh','Bihar','West Bengal']
abbr=dict(zip(states+['All'],['UP','Bihar','WB','All']))
raw=pd.read_csv(root/'data/Ganga_River_CPCB_2013_2024.csv')
raw['BOD']=pd.to_numeric(raw.BOD,errors='coerce')
assert len(raw)==384 and raw.BOD.isna().sum()==1
raw['Endpoint']=raw.Extrema_Type.map({'MAX_MIN':'Minimum','MIN_MAX':'Maximum'})
df=pd.read_csv(root/'results/scored.csv')
assert np.allclose(df.MSE,(df.DO-df.pred)**2)
d=df[df.Model.isin([v,p])]
key=['State','Year','Station_Code','Endpoint']
obs=raw.set_index(key).DO
assert np.allclose(obs.loc[d.set_index(key).index],d.DO)
lag=d.loc[d.Model==p,key+['pred']].copy()
lag.Year-=1
assert np.allclose(obs.loc[lag.set_index(key).index],lag.pred)
pred=d.groupby(key+['DO','Model']).pred.agg(['mean','std','size']).unstack()
assert (pred['size']==10).all().all()
pred=pred['mean'].assign(Seed_SD=pred['std'][v]).reset_index()
save(pred,'station_estimates')
F=['Temperature','pH','EC','BOD','TC']
def parts(q):
    return [('Both',q),('Minimum',q[q.Endpoint=='Minimum']),('Maximum',q[q.Endpoint=='Maximum'])]
def regional(q):
    return [(s,q[q.State==s]) for s in states]+[('All',q)]
stats=[]; corr=[]; tally=[]
for s,g in regional(raw):
    tally.append([s,g.Station_Code.nunique(),len(g[g.Year<=2022]),len(g[g.Year==2023]),len(g[g.Year==2024]),len(g)])
    for ep,w in parts(g):
        for x in F+['DO']:
            r=w[x].dropna()
            stats.append([s,ep,x,len(r),r.min(),r.max(),r.mean(),r.median(),r.std(),r.skew(),100*r.std()/r.mean() if x not in ['Temperature','pH'] else np.nan])
        r=w[w.Year<=2022]
        for x in F:
            corr.append([s,ep,x,r[x].count(),r[x].corr(r.DO)])
for vals,cols,name in [(stats,'State Endpoint Variable N Min Max Mean Median SD Skew CV_pct','summary'),(corr,'State Endpoint Variable N r','correlations'),(tally,'State Stations Train Validation Test Total','counts')]:
    save(pd.DataFrame(vals,columns=cols.split()),name)
periods={'2017-24':(2017,2024),'2023-24':(2023,2024),'2020':(2020,2020),'2023':(2023,2023),'2024':(2024,2024)}
screens=[]; metrics=[]; boots=[]
rng=np.random.default_rng(3316)
for t,(a,b) in periods.items():
    for s,g in regional(pred[pred.Year.between(a,b)&pred.Endpoint.eq('Minimum')]):
        for threshold in [5,4]:
            event=g.DO < threshold
            for model in [p,v]:
                flag=g[model] < threshold
                tp=(flag&event).sum()
                screens.append([t,s,model,threshold,len(g),event.sum(),tp,(~flag&event).sum(),(flag&~event).sum(),(~flag&~event).sum(),tp/event.sum() if event.any() else np.nan,tp/flag.sum() if flag.any() else np.nan])
    for s,g in regional(d[d.Year.between(a,b)]):
        for ep,h in parts(g):
            for (model,seed),q in h.groupby(['Model','Seed']):
                y=q.DO; err=q.pred-y
                ia=1-err.pow(2).sum()/((q.pred-y.mean()).abs()+(y-y.mean()).abs()).pow(2).sum()
                metrics.append([t,s,ep,model,seed,len(y),err.pow(2).mean(),np.sqrt(err.pow(2).mean()),err.abs().mean(),err.mean(),ia,-100*err.sum()/y.sum(),1-err.pow(2).sum()/((y-y.mean())**2).sum()])
            # Resample whole station codes, using identical multiplicities for every seed and both methods.
            m=h.groupby(['Model','Station_Code','Seed']).MSE.mean().unstack()
            k=len(m.loc[p])
            if k==16:
                weights=rng.multinomial(k,[1/k]*k,size=100000)/k
            else:
                draws=np.array(list(itertools.product(range(k),repeat=k)))
                weights=np.column_stack([(draws==j).mean(axis=1) for j in range(k)])
            values=[]; points=[]
            for model in [p,v]:
                z=m.loc[model].to_numpy()
                values.append(np.sqrt(weights@z).mean(axis=1))
                points.append(np.sqrt(z.mean(axis=0)).mean())
            for model,point,arr in zip([p,v,'Gain'],points+[points[0]-points[1]],values+[values[0]-values[1]]):
                boots.append([t,s,ep,model,k,len(weights),point,*np.quantile(arr,[.025,.975])])
screen=pd.DataFrame(screens,columns='Period State Model Threshold N Observed TP FN FP TN Sensitivity Precision'.split())
assert (screen[['TP','FN','FP','TN']].sum(axis=1)==screen.N).all()
save(screen,'low_do')
bs=pd.DataFrame(boots,columns='Period State Endpoint Model Sites Resamples Estimate Lower Upper'.split())
save(bs,'resampling')
ms=pd.DataFrame(metrics,columns='Period State Endpoint Model Seed N MSE RMSE MAE Bias IA PBIAS R2'.split())
save(ms,'extended_per_seed')
ix=['Period','State','Endpoint','Model','N']
mt=ms.drop(columns='Seed').groupby(ix)
save(mt.mean().join(mt.std().add_suffix('_SD')).reset_index(),'extended_metrics')
# Repeat the earlier auxiliary ridge design on the extended input record.
trial=[]; fences=[]
for s in states:
    q=raw[raw.State==s].sort_values(['Station_Code','Endpoint','Year']).copy()
    for year in range(2017,2025):
        end=min(year-1,2022)
        for replace in [False,True]:
            z=q[F].astype(float).copy()
            for x in F:
                tr=z.loc[q.Year<=end,x].dropna()
                a,b=tr.quantile([.25,.75])
                lo,hi=a-1.5*(b-a),b+1.5*(b-a)
                mu=tr[tr.between(lo,hi)].mean()
                mask=z[x].notna()&~z[x].between(lo,hi)
                if replace:
                    fences.append([s,year,end,x,lo,hi,mu,mask[q.Year<=end].sum(),mask[q.Year==year].sum()])
                    z.loc[mask,x]=mu
            z=z.fillna(0)
            tr=z[q.Year<=end]
            z=(z-tr.min())/(tr.max()-tr.min()).replace(0,1)
            prev=z.groupby([q.Station_Code,q.Endpoint]).shift(1)
            for n in (4,5):
                inputs=pd.concat([prev[F[:n]],z[F[:n]]],axis=1).to_numpy()
                i=q.Year.between(2014,end); j=q.Year==year
                fit=Ridge(alpha=1,fit_intercept=True).fit(inputs[i],q.DO[i])
                error=fit.predict(inputs[j])-q.DO[j]
                trial.append([s,year,end,n,replace,len(error),np.mean(error**2)])
save(pd.DataFrame(fences,columns='State Year FitThrough Variable Low High InlierMean TrainingReplaced CurrentReplaced'.split()),'iqr_rules')
aux=pd.DataFrame(trial,columns='State Year FitThrough Features IQR N MSE'.split())
save(aux,'ridge_check')
# Recompute all exact tests from individual predictions and verify archived multiplicity adjustment.
tests=pd.read_csv(root/'results/paired.csv')
ws=[]
for r in tests.itertuples():
    a,b=periods[r.Period]
    sel=df[df.Year.between(a,b)]
    if r.Endpoint!='Both':sel=sel[sel.Endpoint==r.Endpoint]
    m=sel.groupby(['Station_Code','Model']).MSE.mean().unstack()
    delta=(m[r.Comparator]-m[v]).round(12).to_numpy()
    assert [(delta>0).sum(),(delta<0).sum(),(delta==0).sum()]==[r.Wins,r.Losses,r.Ties]
    assert np.isclose(delta.mean(),r.Mean_MSE_gain)
    delta=delta[delta!=0]
    ranks=rankdata(abs(delta))
    w=min(ranks[delta>0].sum(),ranks[delta<0].sum())
    ws.append(w)
    possible=np.array([0.])
    for rank in ranks: possible=np.r_[possible,possible+rank]
    assert abs(min(1,2*np.mean(possible<=w))-r.p)<1e-12
assert len(tests)==96 and tests.p.is_monotonic_increasing
assert np.allclose(np.minimum(1,np.maximum.accumulate(tests.p*np.arange(96,0,-1))),tests.Holm_p)
tests['W']=ws
save(tests,'signed_rank')
print(screen.query("State=='All'")[['Period','Model','Threshold','Observed','TP','FN','FP','TN']].to_string(index=False))
print(bs.query("State=='All' and Model=='Gain'").round(4).to_string(index=False))
print(aux[aux.Year<=2022].groupby(['Features','IQR','State']).MSE.mean().unstack().round(4))
print(pd.read_csv(here/'correlations.csv').query("State=='All'").pivot(index='Variable',columns='Endpoint',values='r'))
