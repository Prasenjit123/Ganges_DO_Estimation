import numpy as np
import pandas as pd
from scipy.stats import rankdata
from core import KEY
from sacre_v33 import NAME

def signed_rank(diff):
    # Enumerate signs via exact dynamic programming with half-rank units.
    d=np.round(diff,12)
    d=d[d!=0]
    ranks=(2*rankdata(abs(d))).astype(int)
    w=ranks[d>0].sum()
    counts=np.array([1])
    for r in ranks:
        counts=np.pad(counts,(0,r))+np.pad(counts,(r,0))
    return min(1.,2*counts[:min(w,ranks.sum()-w)+1].sum()/counts.sum())

def score(p,raw,out):
    d=p.merge(raw[KEY+['DO']],on=KEY,how='left',validate='many_to_one')
    assert d.DO.notna().all()
    d['Endpoint']=d.Extrema_Type.map({'MAX_MIN':'Minimum','MIN_MAX':'Maximum'})
    d['Bias']=d.pred-d.DO
    d['MAE']=d.Bias.abs()
    d['MSE']=d.Bias**2
    d.to_csv(out/'scored.csv',index=False)
    flags=pd.read_csv(out.parent/'data'/'station_continuity_review.csv').Station_Code
    periods={'2017-24':(2017,2024),'2017-22':(2017,2022),'2020-24':(2020,2024),
             '2023-24':(2023,2024),**{str(i):(i,i) for i in range(2017,2025)}}
    metrics,tests,stations=[],[],[]
    for period,(lo,hi) in periods.items():
        a=d[d.Year.between(lo,hi)]
        for ep in ['Both','Minimum','Maximum']:
            b=a if ep=='Both' else a[a.Endpoint==ep]
            for subset,u in [('All',b),('Unflagged',b[~b.Station_Code.isin(flags)])]+list(b.groupby('State')):
                m=u.groupby(['Model','Seed']).agg(N=('DO','size'),MSE=('MSE','mean'),
                      MAE=('MAE','mean'),Bias=('Bias','mean'),var=('DO','var')).reset_index()
                m['RMSE']=np.sqrt(m.MSE)
                m['R2']=1-m.MSE*m.N/(m['var'].replace(0,np.nan)*(m.N-1))
                metrics.append(m.assign(Period=period,Endpoint=ep,Subset=subset))
            s=b.groupby(['Station_Code','Model']).MSE.mean().unstack()
            stations.append(s.assign(Period=period,Endpoint=ep).reset_index())
            if period in ['2017-24','2023-24','2023','2024']:
                for model in ['SA-CRE v3.1','Persistence','SA-CRE v3','Anomaly ridge',
                              'v3.3 without GRU','Minimum only','Maximum only','v3.1 linear control']:
                    delta=(s[model]-s[NAME]).round(12)
                    tests.append(dict(Period=period,Endpoint=ep,Comparator=model,
                        Wins=(delta>0).sum(),Losses=(delta<0).sum(),Ties=(delta==0).sum(),
                        Mean_MSE_gain=delta.mean(),p=signed_rank(delta.to_numpy())))
    z=pd.concat(metrics)
    z.to_csv(out/'per_seed.csv',index=False)
    summary=z.groupby(['Period','Endpoint','Subset','Model']).agg(N=('N','first'),
           RMSE=('RMSE','mean'),Seed_SD=('RMSE','std'),MAE=('MAE','mean'),
           R2=('R2','mean'),Bias=('Bias','mean')).reset_index()
    summary.to_csv(out/'metrics.csv',index=False)
    pd.concat(stations).to_csv(out/'station_mse.csv',index=False)
    x=pd.DataFrame(tests).sort_values('p')
    x['Holm_p']=(x.p*np.arange(len(x),0,-1)).cummax().clip(upper=1)
    x.to_csv(out/'paired.csv',index=False)
    print(summary.query("Subset=='All' and Endpoint=='Both' and Period in ['2017-24','2023-24']").round(5).to_string(index=False))
