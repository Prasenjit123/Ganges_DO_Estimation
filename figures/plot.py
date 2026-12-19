from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
here=Path(__file__).resolve().parent
m=pd.read_csv(here.parent/'results'/'metrics.csv')
m=m[(m.Subset=='All')&m.Period.str.fullmatch('[0-9]{4}')]
fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharex=True)
for ax,ep in zip(axes,['Minimum','Maximum']):
    for name,c,marker,style in [('Persistence','#777777','s','--'),('SA-CRE v3.1','#C2661D','^',':'),('SA-CRE v3.3','#005B78','o','-')]:
        a=m[(m.Model==name)&(m.Endpoint==ep)]
        ax.plot(a.Period.astype(int),a.RMSE,marker=marker,linestyle=style,label=name,c=c,lw=1.65,ms=4)
    ax.set_title(ep+' DO',loc='left',weight='bold',fontsize=11)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(2017,2025))
    ax.tick_params(labelsize=8)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_ylabel('RMSE (mg/L)',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.tight_layout(rect=(0,.1,1,1))
for ext in ['pdf','png']:
    fig.savefig(here/('annual_rmse.'+ext),dpi=400)
