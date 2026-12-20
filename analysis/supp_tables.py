"""Render supplementary tables S2–S8 and S10–S13 from extended.py results."""
from pathlib import Path
import pandas as pd
from math import isnan
base=Path(__file__).resolve().parent
out=base.parent/'supp'
out.mkdir(exist_ok=True)
def load(n):return pd.read_csv(base/f'{n}.csv')
states=['Uttar Pradesh','Bihar','West Bengal','All']
short=dict(zip(states,['UP','Bihar','WB','All']))
v='SA-CRE v3.3'
p='Persistence'
def row(items):lines.append(' & '.join(str(it) for it in items)+r'\\')
def start(cols,header,s=4):
    lines.clear()
    lines.append(r'\begin{center}\small\setlength{\tabcolsep}{'+str(s)+r'pt}\begin{tabular}{@{}'+cols+r'@{}}\toprule')
    row(header)
    lines.append(r'\midrule')
def finish(n):
    lines.append(r'\bottomrule\end{tabular}\end{center}')
    (out/f'S{n}.tex').write_text('\n'.join(lines)+'\n')
def group(i):
    if i:lines.append(r'\midrule')
def num(x,d=3):
    return '--' if isnan(x) else '$'+f'{x:.{d}f}'+'$'
def period(t):return t.replace('-','--20')
lines=[]
df=load('summary')
start('llrrrrrrrr',['State','Variable','$n$','Min','Max','Mean','Median','SD',r'CV (\%)','Skew'],3.8)
for i,s in enumerate(states[:3]):
    group(i)
    for j,k in enumerate(df[(df.State==s)&df.Endpoint.eq('Both')].itertuples()):
        f=0 if k.Variable=='TC' else 2
        row([short[s] if not j else '',k.Variable.replace('Temperature','Temp.'),k.N,*[num(x,f) for x in [k.Min,k.Max,k.Mean,k.Median,k.SD]],num(k.CV_pct,1),num(k.Skew,2)])
finish(2)
df=load('correlations')
start('llrrrrr',['State','DO row','Temp.','pH','EC','BOD','TC'],7)
for i,s in enumerate(states):
    group(i)
    for j,e in enumerate(['Both','Minimum','Maximum']):
        g=df[(df.State==s)&(df.Endpoint==e)].set_index('Variable')
        row([short[s] if not j else '',e,*[num(g.loc[x,'r']) for x in ['Temperature','pH','EC','BOD','TC']]])
finish(3)
df=load('ridge_check')
start('llcrrr',['Target years','Inputs','Replace','UP','Bihar','WB'],8)
for i,(a,b) in enumerate([(2017,2019),(2017,2022),(2023,2024)]):
    group(i)
    g=df[df.Year.between(a,b)].groupby(['Features','IQR','State']).MSE.mean()
    for n,r in [(4,False),(4,True),(5,False),(5,True)]:
        row([f'{a}--{b}' if n==4 and not r else '','Four' if n==4 else 'Four + TC','Yes' if r else 'No',*[num(g.loc[n,r,s]) for s in states[:3]]])
finish(4)
df=load('extended_metrics')
start('lllrrrrrr',['Panel','DO','Rule','MSE','RMSE','MAE','Bias','IA',r'PBIAS (\%)'],4)
for i,(s,t) in enumerate([(s,'2017-24') for s in states]+[('All','2023-24')]):
    group(i)
    for j,e in enumerate(['Minimum','Maximum','Both']):
        g=df[(df.State==s)&(df.Endpoint==e)&(df.Period==t)].set_index('Model')
        for model in [p,v]:
            z=g.loc[model]
            row([('Recent' if i==4 else short[s]) if j==0 and model==p else '',e if model==p else '','Lag' if model==p else 'v3.3',*[num(z[x]) for x in ['MSE','RMSE','MAE','Bias','IA']],num(z.PBIAS,2)])
finish(5)
df=load('low_do')
start('lrlrrrrrr',['Panel','Cutoff','Rule','$n$','Observed','TP','FN','FP','TN'],6)
for i,(s,t) in enumerate([(s,'2017-24') for s in states]+[('All','2023-24')]):
    group(i)
    for j,z in enumerate(df[(df.Period==t)&(df.State==s)].itertuples()):
        row([('Recent' if i==4 else short[s]) if not j else '',z.Threshold if j%2==0 else '',z.Model,z.N,z.Observed,z.TP,z.FN,z.FP,z.TN])
finish(6)
df=load('station_estimates')
start('llrrrrr',['Year','State','Station','Observed','Persistence','v3.3','Seed SD'],6)
for _,z in df[(df.Endpoint=='Minimum')&(df.DO<4)].sort_values(['Year','Station_Code']).iterrows():
    row([z.Year,short[z.State],z.Station_Code,num(z.DO,1),num(z.Persistence,1),num(z[v]),num(z.Seed_SD)])
finish(7)
df=load('resampling')
start('lllrrrrr',['Period','Group','DO','Lag','v3.3','Gain','2.5th','97.5th'],5)
for i,t in enumerate(['2017-24','2020','2023','2024','2023-24']):
    group(i)
    for j,(s,e) in enumerate([(s,'Both') for s in states[:3]]+[('All',e) for e in ['Minimum','Maximum','Both']]):
        q=df[(df.Period==t)&(df.State==s)&(df.Endpoint==e)].set_index('Model')
        row([period(t) if j==0 else '',short[s],e,num(q.loc[p,'Estimate']),num(q.loc[v,'Estimate']),*[num(q.loc['Gain',k]) for k in ['Estimate','Lower','Upper']]])
finish(8)
df=load('signed_rank')
order=['Persistence','Anomaly ridge','SA-CRE v3','SA-CRE v3.1','v3.1 linear control','Minimum only','Maximum only','v3.3 without GRU']
for n,t in enumerate(['2017-24','2023','2024','2023-24'],10):
    start('llrrrrrrr',['DO','Comparator','Win','Loss','Tie','$W$',r'$\Delta$MSE','$p$','$p_H$'],3.9)
    for i,e in enumerate(['Both','Minimum','Maximum']):
        group(i)
        x=df[(df.Period==t)&(df.Endpoint==e)].set_index('Comparator')
        for j,model in enumerate(order):
            z=x.loc[model]
            row([e if j==0 else '',model,int(z.Wins),int(z.Losses),int(z.Ties),f'{z.W:g}',num(z.Mean_MSE_gain,4),num(z.p,6),num(z.Holm_p,5)])
    finish(n)
