"""Generate the five LaTeX tables from the archived and supplemental analyses."""
import pandas as pd,sys
from pathlib import Path
root=Path(sys.argv[1])
here=Path(__file__).resolve().parent
m=pd.read_csv(root/'results/metrics.csv')
s=pd.read_csv(here/'diagnostics.csv')
rf=pd.read_csv(here/'forest.csv')
b=chr(92)
out=[]
def start(n,title,cols,headers):
    out.append(r'\clearpage'+'\n'+r'\tabtitle{'+str(n)+'}{'+title+'}\n'+r'\begin{center}\setlength{\tabcolsep}{5pt}\begin{tabular}{@{}'+cols+r'@{}}\toprule')
    for row in headers:line(row)
    out.append(r'\midrule')
def line(row):
    out.append(' & '.join([f'{a:.4f}' if isinstance(a,float) else str(a) for a in row])+b+b)
def end(note):
    out.append(r'\bottomrule\end{tabular}\end{center}'+'\n'+r'\tightnote{'+note+'}')
def get(mod,t,ep='Both',subset='All'):
    return m[(m.Model==mod)&(m.Period==t)&(m.Endpoint==ep)&(m.Subset==subset)].iloc[0]
v='SA-CRE v3.3'
start(1,'Monitoring panel and observed annual DO ranges, 2013--2024','llrr',[['State','CPCB station codes','Pairs',r'Range (\mg)']])
line(['Uttar Pradesh','1046, 1062*, 1067*, 1070*, 1146',60,'5.8--12.5'])
line(['Bihar','1074*, 1818*, 2552*, 3117*, 3118*',60,'3.7--13.0'])
line(['West Bengal','1052, 1053, 1054, 1080, 1470, 1472',72,'2.5--12.5'])
end('Each pair comprises one reported annual minimum and maximum per station. An asterisk denotes a code with an unresolved change in its location description. Absence of a flag does not verify site continuity.')
start(2,'Apparent training error and temporal evaluations of SA-CRE v3.3','llrrr',[['Estimation years','Fit through','$N$','RMSE','MAE']])
for label,period,through in [('2017--2022, fitted','Apparent 2017-22','2022'),('2017--2022, rolling','Rolling 2017-22','$t-1$'),('2023, validation','2023','2022'),('2024, retrospective test','2024','2022'),('2023--2024, combined','2023-24','2022'),('2017--2024, combined','2017-24','Varying')]:
    q=s[(s.Model=='v33')&(s.Endpoint=='Both')&(s.Period==period)].iloc[0]
    line([label,through,q.N,q.RMSE,q.MAE])
end(r'Errors in \mg{}. $N$ counts extrema per run. Both 2017--2022 rows score the same 192 observations. The first uses fitted values. The second uses only earlier years for fitting. The combined rows pool observations before scoring. Outcomes in both 2023 and 2024 informed model selection.')
start(3,'Errors in reconstructing annual DO extrema by method and period','lrrrr',[[r'Estimator',r'\multicolumn{2}{c}{2017--2024}',r'\multicolumn{2}{c}{2023--2024}'],['','RMSE','MAE','RMSE','MAE']])
for mod,lab in [('Persistence','Persistence'),('station_mean','Historical station mean'),('half_recent','Smoothed persistence'),('Anomaly ridge','Anomaly ridge'),('RF_history','Forest, history'),('RF_water','Forest, history and water'),('SA-CRE v3','SA-CRE v3'),('SA-CRE v3.1','SA-CRE v3.1'),('Minimum only','v3.1 + minimum adjustment'),('Maximum only','v3.1 + maximum adjustment'),('v3.3 without GRU','v3.3 without GRU'),(v,v),('blend','Equal blend, v3 and v3.3')]:
    row=[lab]
    for t in ['2017-24','2023-24']:
        if mod.startswith('RF'):
            u=rf[(rf.Model==mod)&(rf.Year>=int(t[:4]))].groupby('Seed')[['sq','ae']].mean()
            row.extend([u.sq.pow(.5).mean(),u.ae.mean()])
        else:
            a=get(mod,t) if mod in set(m.Model) else s[(s.Model==mod)&(s.Period==t)&(s.Endpoint=='Both')].iloc[0]
            row.extend([a.RMSE,a.MAE])
    line(row)
end(r'Errors in \mg{}. The final two years also enter the eight-year comparison. Each single adjustment leaves the other v3.1 endpoint unchanged. The forests and the equal blend are supplementary comparisons. GRU denotes gated recurrent unit.')
start(4,'Persistence and SA-CRE v3.3 errors for annual minima and maxima','llrrrr',[['Period','Endpoint',r'\multicolumn{2}{c}{Persistence}',r'\multicolumn{2}{c}{SA-CRE v3.3}'],['','','RMSE','$R^2$','RMSE','$R^2$']])
for t in ['2017-24','2023','2024','2023-24']:
    for ep in ['Minimum','Maximum','Both']:
        a,c=get('Persistence',t,ep),get(v,t,ep)
        line([t.replace('-24','--2024'),ep,a.RMSE,a.R2,c.RMSE,c.R2])
end(r'RMSE in \mg{}. Each year contributes 16 minima and 16 maxima. The combined $R^2$ uses a single mean over all observations in the indicated period.')
start(5,'Pooled RMSE by state and for the eight unflagged stations','llrrr',[['Period','Stations','$N$','Persistence','SA-CRE v3.3']])
for t in ['2017-24','2023-24','2024']:
    for group in ['Uttar Pradesh','Bihar','West Bengal','Unflagged']:
        a,c=get('Persistence',t,subset=group),get(v,t,subset=group)
        line([t.replace('-24','--2024'),group,a.N,a.RMSE,c.RMSE])
end(r'RMSE in \mg{} for $N$ extrema per run. The unflagged rows rescore the original fits at the eight codes without asterisks in Table~1. These observations also enter the state totals.')
(here.parent/'tables.tex').write_text('\n'.join(out)+'\n')
