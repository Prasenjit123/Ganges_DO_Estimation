import numpy as np
from core import prepare,cutoff,mask
from sacre_v2 import region, running_mean, prior,ordered
from scipy.spatial.distance import cdist

def candidates(raw,t):
    f=prepare(mask(raw,t),cutoff(t),t)
    n=f.fit_count
    h=f.history
    mu=running_mean(h)
    reg=lambda x:region(x,f.states,np.mean)
    dev=h-mu
    x=f.water
    w=x[1:]
    an=w-running_mean(x[:-1])
    dx=w-x[:-1]
    cat=lambda *a:np.concatenate(a,axis=-1)
    lags=cat(dev,h-reg(h),h-np.array([6,10]))
    inputs={'change':dx,'anomaly':an,'level':w,
            'regional':cat(reg(an),reg(dx),reg(w)),
            'mixed':cat(w,an,dx,reg(an),reg(dx),reg(w)),
            'lag':cat(lags,w,an,dx,reg(an),reg(w)),
            'bounded':np.tanh(cat(an,dx,reg(an),reg(dx))),
            'history':lags}
    bases={'prior':prior(f),'last':h,'robust':mu+dev*np.exp(-.5*dev**2),
           'mean':mu,'half':mu+.5*dev}
    out={k:v[-1] for k,v in bases.items()}
    y=h[1:n+1]
    residuals=np.column_stack([(y-b[:n]).reshape(-1,2) for b in bases.values()])
    for name,X in inputs.items():
        train=X[:n].reshape(n*16,-1)
        query=X[-1]
        for kernel in ('linear','rbf'):
            if kernel=='linear':
                K=train@train.T
                L=query@train.T
                penalties=[5,25,100]
            else:
                K=np.exp(-cdist(train,train,'sqeuclidean')/(2*X.shape[-1]))
                L=np.exp(-cdist(query,train,'sqeuclidean')/(2*X.shape[-1]))
                penalties=[.25,1,4]
            for a in penalties:
                z=L@np.linalg.solve(K+a*np.eye(len(K)),residuals)
                for j,(b,v) in enumerate(bases.items()):
                    out[f'{b}-{name}-{kernel}-{a}']=v[-1]+z[:,2*j:2*j+2]
    return out
