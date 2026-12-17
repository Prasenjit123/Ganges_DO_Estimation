import itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); e=y-p; mse=np.mean(e**2); ss=np.sum((y-y.mean())**2); den=np.sum((np.abs(p-y.mean())+np.abs(y-y.mean()))**2)
    return dict(MSE=mse,RMSE=np.sqrt(mse),MAE=np.mean(abs(e)),R2=1-np.sum(e**2)/ss if ss else np.nan,IA=1-np.sum(e**2)/den if den else np.nan,PBIAS=100*e.sum()/y.sum() if y.sum() else np.nan)

def summaries(d):
    rows=[]
    for (s,m,split,seed),g in d.groupby(['State','Model','Split','Seed']):
        rows.append(dict(State=s,Model=m,Split=split,Seed=seed,**metrics(g.DO,g.pred)))
    r=pd.DataFrame(rows); summary=r.groupby(['State','Model','Split'])[list(metrics([1,2],[1,2]))].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]
    return r,summary.reset_index()

def signrank(diff):
    d=np.asarray(diff); d=d[~np.isclose(d,0,rtol=0,atol=1e-12)]; n=len(d)
    if not n: return 0.,1.,0
    ranks=rankdata(np.abs(d)); t=ranks[d>0].sum(); total=ranks.sum(); w=min(t,total-t)
    # Exhaustive conditional sign permutations, valid for ties under exchangeable signs.
    values=np.array([min(np.dot(bits,ranks),total-np.dot(bits,ranks)) for bits in itertools.product([0,1],repeat=n)])
    return float(w),float(np.mean(values<=w+1e-12)),n

def statistics(test):
    t=test.assign(sq=(test.DO-test.pred)**2).groupby(['State','Model','Station_Code']).sq.mean().unstack('Model'); rows=[]
    for s,g in t.groupby(level=0):
        g=g.droplevel(0).dropna(axis=1,how='all')
        for m in g.columns:
            if m=='SA-CRE': continue
            d=(g[m]-g['SA-CRE']).dropna();
            if len(d)!=len(g): raise ValueError('Missing paired station: '+str(m))
            w,p,n=signrank(d)
            rows.append(dict(State=s,Comparator=m,n=len(d),n_nonzero=n,improved=int((d>0).sum()),W=w,p=p))
    a=pd.DataFrame(rows); a['p_Holm']=np.nan
    for _,g in a.groupby('State'):
        idx=g.sort_values('p').index; adj=np.maximum.accumulate(a.loc[idx,'p'].to_numpy()*np.arange(len(idx),0,-1)); a.loc[idx,'p_Holm']=np.minimum(1,adj)
    return a

def station_intervals(test):
    rows=[]; a=test.assign(sq=(test.DO-test.pred)**2).groupby(['State','Model','Station_Code']).sq.mean()
    for (s,m),g in a.groupby(level=[0,1]):
        v=g.to_numpy(); n=len(v); b=np.sqrt(np.mean(v[np.array(list(itertools.product(range(n),repeat=n)))],axis=1))
        rows.append(dict(State=s,Model=m,n=n,RMSE=np.sqrt(v.mean()),low=np.quantile(b,.025),high=np.quantile(b,.975)))
    return pd.DataFrame(rows)

def environmental(test):
    g=test.groupby(['State','Model','Station_Code','Extrema_Type'],as_index=False).agg(DO=('DO','first'),pred=('pred','mean'))
    rows=[]
    for (s,m),a in g.groupby(['State','Model']):
        b=a[a.Extrema_Type=='MAX_MIN']; c=a[a.Extrema_Type=='MIN_MAX']; pair=b.merge(c,on='Station_Code',suffixes=('_min','_max'))
        for threshold in [4.,5.]:
            obs=b.DO<threshold; pr=b.pred<threshold
            rows.append(dict(State=s,Model=m,threshold=threshold,observed_below=int(obs.sum()),detected=int((obs&pr).sum()),missed=int((obs&~pr).sum()),false_positive=int((~obs&pr).sum()),crossed_extrema=int((pair.pred_min>pair.pred_max).sum()),minimum_MSE=float(np.mean((b.DO-b.pred)**2)),maximum_MSE=float(np.mean((c.DO-c.pred)**2))))
    return pd.DataFrame(rows)

def plot_results(test,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(folder); folder.mkdir(exist_ok=True,parents=True)
    g=test[test.Model=='SA-CRE'].groupby(['State','Station_Code','Extrema_Type'],as_index=False).agg(DO=('DO','first'),pred=('pred','mean'),SD=('pred','std'))
    for s,a in g.groupby('State'):
        fig,axs=plt.subplots(2,1,figsize=(8,6),layout='constrained')
        for ax,(c,b) in zip(axs,a.groupby('Extrema_Type')):
            x=np.arange(len(b)); ax.plot(x,b.DO,'ko-',label='Observed'); ax.errorbar(x,b.pred,yerr=b.SD.fillna(0),fmt='s--',label='Estimated ± seed SD'); ax.set_xticks(x,b.Station_Code.astype(str)); ax.set_ylabel('DO (mg/L)'); ax.set_title('Minimum DO' if c=='MAX_MIN' else 'Maximum DO'); ax.legend()
        fig.suptitle(s); fig.savefig(folder/f'{s.replace(" ","_")}_DO.png',dpi=300); plt.close(fig)
