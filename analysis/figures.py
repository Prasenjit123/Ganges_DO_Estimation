from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(sys.argv[1])
out=Path(__file__).resolve().parent.parent/'figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#82939e','ytick.major.size':0,'axes.axisbelow':True,'pdf.fonttype':42,'axes.labelcolor':'#162d3a','text.color':'#162d3a','axes.titlecolor':'#162d3a'})
def save(fig,n):
    fig.savefig(out/f'Fig{n}.pdf',bbox_inches='tight',pad_inches=.09)
    fig.savefig(out/f'Fig{n}.png',dpi=450,bbox_inches='tight',pad_inches=.09)
blue='#005678';orange='#af4519';dark='#192d3d'
m=pd.read_csv(root/'results/metrics.csv')
d=pd.read_csv(root/'results/scored.csv')
v='SA-CRE v3.3'
fig,ax=plt.subplots(2,1,figsize=(7.35,5.25),sharex=True)
for j,ep in enumerate(['Minimum','Maximum']):
    a=ax[j]
    a.set_title(['(a)  Annual minimum','(b)  Annual maximum'][j],loc='left',fontweight='bold',fontsize=11)
    data=m[(m.Endpoint==ep)&(m.Subset=='All')&m.Period.str.fullmatch('[0-9]{4}')]
    a.grid(axis='y',color='#dbe3e7')
    a.axvspan(2022.5,2024.3,color='#eff3f5',zorder=-1)
    for mod,c,ls,mk in [('Persistence',orange,'--','s'),(v,blue,'-','o')]:
        b=data[data.Model==mod]
        a.plot(b.Period.astype(int),b.RMSE,ls,marker=mk,color=c,lw=1.7,ms=5,label=mod)
    a.set(xlim=(2016.75,2024.25),ylabel='RMSE (mg/L)',ylim=(0,1.25 if j==0 else 1.85))
    a.set_xticks(range(2017,2025))
ax[0].legend(ncol=2,frameon=False,loc='lower left',fontsize=9)
fig.tight_layout(h_pad=1.1)
save(fig,1)
s=pd.read_csv(root/'results/station_mse.csv')
codes=[1046,1062,1067,1070,1146,1074,1818,2552,3117,3118,1052,1053,1054,1080,1470,1472]
flags=pd.read_csv(root/'data/station_continuity_review.csv').Station_Code.to_list()
fig,axs=plt.subplots(1,2,figsize=(7.55,5.55))
y=np.arange(16)
for j,(period,title) in enumerate([('2017-24','(a)  2017–2024'),('2024','(b)  2024')]):
    a=axs[j]
    b=s[(s.Period==period)&(s.Endpoint=='Both')].set_index('Station_Code').loc[codes]
    for u in [4.5,9.5]:a.axhline(u,lw=.8,color='#9cabb1')
    a.grid(axis='x',color='#e1e6eb')
    a.hlines(y,np.sqrt(b.Persistence),np.sqrt(b[v]),lw=1.5,color='#9cabb1')
    for model,c,mk in [('Persistence',orange,'s'),(v,blue,'o')]:
        a.scatter(np.sqrt(b[model]),y,color=c,s=26,marker=mk,label=model,zorder=4,edgecolors='white',lw=.35)
    a.set(yticks=y,ylim=(15.55,-.55),xlabel='Station RMSE (mg/L)',xlim=(0,2.72))
    a.set_yticklabels([str(c)+(' *' if c in flags else '') for c in codes] if j==0 else [])
    a.set_title(title,loc='left',weight='bold',fontsize=11)
    if j==0:
        for yy,label in [(2,'Uttar Pradesh'),(7,'Bihar'),(12.5,'West Bengal')]:
            a.text(-.76,yy,label,va='center',rotation=90,ha='center',fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
fig.subplots_adjust(bottom=.18,left=.15,wspace=.08,top=.92,right=.99)
save(fig,2)
fig,axs=plt.subplots(2,1,figsize=(7.2,5.3))
for i,(code,ep) in enumerate([(3118,'Maximum'),(1062,'Minimum')]):
    a=axs[i]
    a.grid(axis='y',color='#dbe3e7')
    q=d[(d.Station_Code==code)&(d.Endpoint==ep)]
    for label,mod,col,c,ls,mk in [('Observed',v,'DO',dark,'-','D'),('Persistence','Persistence','pred',orange,'--','s'),(v,v,'pred',blue,':','o')]:
        b=q[q.Model==mod].groupby('Year')[col].mean()
        a.plot(b.index,b,ls,marker=mk,ms=5,color=c,lw=1.9,label=label)
    a.set_title(['(a)  Bhagalpur (3118), annual maximum','(b)  Garhmukteshwar (1062), annual minimum'][i],loc='left',fontsize=11,weight='bold')
    a.set(ylabel='DO (mg/L)',xticks=range(2017,2025),ylim=[(7.4,12.6),(5.8,9.6)][i])
fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
fig.tight_layout(rect=[0,.07,1,1])
save(fig,3)
