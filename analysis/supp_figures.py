"""Draw the temporal protocol and measured versus estimated extrema."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pathlib import Path
home=Path(__file__).resolve().parent
dest=home.parent/'figures'
ink='#183247'; c='#005779'; warm='#aa4218'; grey='#83959d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
fig,ax=plt.subplots(figsize=(8.4,7.7))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,10),ylim=(0,10));ax.axis('off')
def tag(x,y,s,size=10,b=False,ha='center',color=ink):
    ax.text(x,y,s,weight='bold' if b else 'normal',fontsize=size,ha=ha,va='center',color=color)
def box(x1,x2,lo,hi,head,body,edge=c):
    ax.add_patch(Rectangle((x1,lo),x2-x1,hi-lo,facecolor='#f3f7f8',edgecolor=edge,lw=1.1))
    tag((x1+x2)/2,hi-.29,head,11,True,color=edge)
    tag((x1+x2)/2,(lo+hi-.45)/2,body,10)
def arrow(x,hi,lo):
    ax.add_patch(FancyArrowPatch((x,hi),(x,lo),arrowstyle='-|>',mutation_scale=13,color=ink,lw=1.3))
tag(.12,9.76,'(a)  Information available for year t',13,True,'left')
box(.15,9.85,8.16,9.35,'Station records','Earlier DO minima and maxima through t − 1  •  Water quality extrema through t\nAll DO observations for year t withheld during estimation')
for x in [2.45,7.55]:arrow(x,8.16,7.72)
box(.15,4.82,5.53,7.7,'Annual minimum','Two annual steps, 20 features each\nSix-unit GRU and ridge regressions\nRegional mean and local departures\nAdjustment toward recent site contrasts')
box(5.18,9.85,5.53,7.7,'Annual maximum','Station mean and lag departure\nTwo ridge corrections\nWeight on persistence increases\nas the previous three maxima stabilize',warm)
for x in [2.45,7.55]:arrow(x,5.53,5.12)
box(.15,9.85,4.1,5.1,'Paired estimate','Enforce 0 ≤ minimum ≤ maximum, then compare with measured DO')
tag(.12,3.57,'(b)  Fitting and scoring years',13,True,'left')
colors=['#205a77','#b75224','#dbe3e7','#ffffff']
for j in range(12):tag(2.68+j*.61,3.12,str(2013+j),9)
for i,t in enumerate(range(2017,2025)):
    y=2.8-i*.302
    tag(.15,y,('Rolling ' if t<=2022 else 'Fixed ')+str(t),9,i>5,'left')
    for j,yr in enumerate(range(2013,2025)):
        ix=0 if yr<=min(2022,t-1) else 1 if yr==t else 2 if yr<t else 3
        ax.add_patch(Rectangle((2.39+j*.61,y-.132),.57,.26,facecolor=colors[ix],edgecolor='#cad8df',lw=.4))
for x,idx,n in [(.2,0,'Fit history'),(2.78,1,'Score'),(4.75,2,'Updated history only'),(8.08,3,'Unused')]:
    ax.add_patch(Rectangle((x,.074),.26,.2,facecolor=colors[idx],edgecolor=grey,lw=.6))
    tag(x+.38,.17,n,9,False,'left')
fig.savefig(dest/'FigS1.pdf',bbox_inches='tight',pad_inches=.02)
plt.close()
df=pd.read_csv(home/'station_estimates.csv')
codes=[1046,1062,1067,1070,1146,1074,1818,2552,3117,3118,1052,1053,1054,1080,1470,1472]
fig,axs=plt.subplots(2,2,figsize=(8.25,8.55))
fig.subplots_adjust(top=.915,left=.11,right=.99,bottom=.064,wspace=.19,hspace=.23)
y=np.arange(len(codes))
for i,yr in enumerate([2020,2024]):
    for j,ep in enumerate(['Minimum','Maximum']):
        a=axs[i,j]
        q=df[(df.Year==yr)&(df.Endpoint==ep)].set_index('Station_Code').loc[codes]
        a.set_title(f"({chr(97+i*2+j)})  {yr}   {ep} DO",fontsize=11,weight='bold',loc='left',color=ink)
        a.set(ylim=(15.6,-.6),yticks=y)
        a.set_yticklabels(codes,fontsize=9)
        a.set_xlim((2.65,10.1) if j==0 else (5.75,13.15))
        a.tick_params(axis='both',length=0,pad=4,labelsize=9)
        a.spines[:].set_visible(False)
        a.grid(axis='x',color='#e1e8eb',lw=.6)
        a.axhspan(4.5,9.5,facecolor='#f2f6f7',zorder=-4)
        if j==0:
            for h,ls in [(4,':'),(5,'--')]:a.axvline(h,ls=ls,color=grey,lw=1.1)
            a.set_ylabel('Station code',labelpad=5)
        a.hlines(y,q.DO,q['SA-CRE v3.3'],color=grey,lw=1.2,zorder=2)
        a.scatter(q.Persistence,y+.19,color=warm,marker='^',s=23,zorder=3,label='Persistence')
        a.scatter(q.DO,y,marker='o',s=32,facecolor='white',edgecolor=ink,lw=1.05,zorder=4,label='Observed')
        a.errorbar(q['SA-CRE v3.3'],y-.15,xerr=q.Seed_SD,fmt='s',ms=4.1,color=c,capsize=2,elinewidth=.7,zorder=5,label='SA-CRE v3.3')
        if i==1:a.set_xlabel('Dissolved oxygen (mg/L)',labelpad=5)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.005))
fig.savefig(dest/'FigS2.pdf',bbox_inches='tight',pad_inches=.06)
