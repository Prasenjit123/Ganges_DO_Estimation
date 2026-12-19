from models import *
from sacre_v3 import correct,deviations
def refine(raw,t,base):
    f=prepare(mask(raw,t),cutoff(t),t)
    h=f.history
    mu=running_mean(h)
    x=f.water
    n=f.fit_count
    lag=h[-1]
    rms=np.std(h[-3:],axis=0)
    shift=np.abs(h[-1]-h[-2])
    out={}
    for k,z in [('std',rms),('shift',shift),('state',region(shift[None],f.states,np.mean)[0])]:
        for s in [.2,.5,1.]:
            w=np.exp(-z/s)
            out[f'{k}-{s}']=lag+(base-lag)*(.5+1-w)
            out[f'{k}-{s}-only']=lag+(base-lag)*(1-w)
    for k,z in [('last',lag),('mean',mu[-1]),('recent',h[-3:].mean(0)),('median',np.median(h,0)),('prior',prior(f)[-1])]:
        out[k+'local']=base+.5*deviations((z-base)[None],f.states)[0]
        out[k+'reg']=base+.5*region((z-base)[None],f.states,np.mean)[0]
    d=h-mu
    robust=mu+d*np.exp(-.5*d*d)
    med=np.stack([np.median(x[:j],axis=0) for j in range(1,len(x))])
    a=x[1:]-med
    c=deviations(x[:-1],f.states)
    b=deviations(x[1:],f.states)
    cat=lambda *args:np.concatenate(args,axis=-1)
    for key,X in [('contrast',c),('now',b),('lag',x[:-1]),('change',a),('joint',cat(a,c)),('all',cat(a,c,b)),('level',x[1:]),('delta',x[1:]-x[:-1])]:
        for penalty in [10,25,50]:
            y=h[1:n+1]-robust[:n]
            q=robust[-1]+correct(X,y,penalty)
            out[f'{key}-{penalty}']=q
            out[f'{key}-tanh-{penalty}']=robust[-1]+correct(np.tanh(X),y,penalty)
    return out
