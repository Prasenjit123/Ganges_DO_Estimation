"""New PyTorch implementation of the SA-CRE architecture, not a byte-identical C38 port."""
import random,time
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
MEMBERS=['RNN','GRU','GRU-LSTM','Bi-GRU']
CLASSICAL=['MLR','Ridge','PR','SVR','RBFN','GRNN','RF','GB']
NEURAL=['MLP','RNN','GRU','GRU-LSTM','Bi-GRU','DRNN','LSTM','AT-LSTM']
MODELS=CLASSICAL+NEURAL

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def device_for(cfg):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device'])

class Branch(nn.Module):
    def __init__(self,name,d,h,steps,drop):
        super().__init__(); self.name=name; self.drop=nn.Dropout(drop)
        if name=='MLP': self.r=nn.Sequential(nn.Flatten(),nn.Linear(d*steps,h),nn.Tanh()); out=h
        elif name in ('RNN','DRNN'): self.r=nn.RNN(d,h,num_layers=2 if name=='DRNN' else 1,batch_first=True); out=h
        elif name in ('GRU','Bi-GRU','GRU-LSTM'):
            self.r=nn.GRU(d,h,batch_first=True,bidirectional=name=='Bi-GRU'); out=h*2 if name in ('Bi-GRU','GRU-LSTM') else h
            if name=='GRU-LSTM': self.second=nn.LSTM(h,h*2,batch_first=True)
        elif name in ('LSTM','AT-LSTM'):
            self.r=nn.LSTM(d,h,batch_first=True); out=h
            if name=='AT-LSTM': self.att=nn.Linear(h,1)
        else: raise ValueError(name)
        self.head=nn.Linear(out,1)
    def forward(self,x):
        if self.name=='MLP': z=self.r(x)
        else:
            z,h=self.r(x)
            if self.name=='Bi-GRU': z=torch.cat([h[-2],h[-1]],dim=1)
            elif self.name=='GRU-LSTM': z=self.second(z)[0][:,-1]
            elif self.name=='AT-LSTM': z=(z*torch.softmax(self.att(z),dim=1)).sum(1)
            else: z=z[:,-1]
        return self.head(self.drop(z)).squeeze(-1)

class Ensemble(nn.Module):
    def __init__(self,d,h,steps,drop):
        super().__init__(); self.branches=nn.ModuleList([Branch(m,d,h,steps,drop) for m in MEMBERS])
    def forward(self,x): return torch.stack([m(x) for m in self.branches],dim=1)

def fit_predict(name, X, y, Xnew, cfg, hp, seed):
    """Return predictions in scaled units and measured fit/inference metadata."""
    seed_all(seed); dev=device_for(cfg); start=time.perf_counter(); nparam=None
    if name in CLASSICAL:
        a=X.reshape(len(X),-1); b=Xnew.reshape(len(Xnew),-1); sigma=hp.get('sigma',.5)
        with threadpool_limits(limits=1):
            if name=='GRNN':
                fit=time.perf_counter()-start; t=time.perf_counter(); dist=cdist(b,a,'sqeuclidean'); z=-dist/(2*sigma**2); z-=z.max(axis=1,keepdims=True); w=np.exp(z)
                pred=w@y/w.sum(axis=1); infer=time.perf_counter()-t
                return pred,{'fit_seconds':fit,'inference_seconds':infer,'trainable_parameters':None,'timing_note':'GRNN stores training samples; kernels computed at inference'}
            if name=='RBFN':
                centers=KMeans(n_clusters=min(hp.get('centers',12),len(a)),random_state=seed,n_init=3).fit(a).cluster_centers_
                basis=lambda x: np.exp(-cdist(x,centers,'sqeuclidean')/(2*sigma**2))
                est=Ridge(alpha=.01).fit(basis(a),y); fit=time.perf_counter()-start; t=time.perf_counter(); pred=est.predict(basis(b)); infer=time.perf_counter()-t
                return pred,{'fit_seconds':fit,'inference_seconds':infer,'trainable_parameters':None}
            est={'MLR':lambda:LinearRegression(),'Ridge':lambda:Ridge(alpha=hp['alpha']),
                 'PR':lambda:make_pipeline(PolynomialFeatures(hp['degree'],include_bias=False),Ridge(alpha=hp['alpha'])),
                 'SVR':lambda:SVR(C=hp['C'],epsilon=hp['epsilon']),
                 'RF':lambda:RandomForestRegressor(n_estimators=100,max_depth=hp['depth'],random_state=seed,n_jobs=1),
                 'GB':lambda:GradientBoostingRegressor(n_estimators=100,max_depth=hp['depth'],learning_rate=.05,random_state=seed)}[name]()
            est.fit(a,y); fit=time.perf_counter()-start; t=time.perf_counter(); pred=est.predict(b); infer=time.perf_counter()-t
        return pred,{'fit_seconds':fit,'inference_seconds':infer,'trainable_parameters':None}
    h=hp.get('hidden',cfg['hidden']); epochs=hp['epochs']; beta=hp.get('beta',0.)
    model=(Ensemble(X.shape[2],h,X.shape[1],cfg['dropout']) if name=='SA-CRE' else Branch(name,X.shape[2],h,X.shape[1],cfg['dropout'])).to(dev)
    nparam=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']); xt=torch.as_tensor(X,dtype=torch.float32,device=dev); yt=torch.as_tensor(y,dtype=torch.float32,device=dev)
    for _ in range(epochs):
        model.train()
        for ix in torch.randperm(len(xt),device=dev).split(cfg['batch_size']):
            opt.zero_grad(); p=model(xt[ix]); target=yt[ix]
            loss=((1-beta)*(p-target[:,None]).square().mean()+beta*(p.mean(1)-target).square().mean()) if name=='SA-CRE' else (p-target).square().mean()
            loss.backward(); opt.step()
    if dev.type=='cuda': torch.cuda.synchronize()
    fit=time.perf_counter()-start; t=time.perf_counter(); model.eval()
    with torch.no_grad():
        p=model(torch.as_tensor(Xnew,dtype=torch.float32,device=dev)); p=p.mean(1) if name=='SA-CRE' else p
        pred=p.cpu().numpy()
    if dev.type=='cuda': torch.cuda.synchronize()
    if not np.isfinite(pred).all(): raise FloatingPointError(f'Nonfinite {name} predictions')
    return pred,{'fit_seconds':fit,'inference_seconds':time.perf_counter()-t,'trainable_parameters':nparam}

def grid(name,cfg):
    if name=='SA-CRE': return [dict(epochs=e,beta=b,hidden=cfg['hidden']) for e in cfg['epoch_grid'] for b in cfg['beta_grid']]
    if name in NEURAL: return [dict(epochs=e,hidden=h) for e in cfg['epoch_grid'] for h in sorted(set([max(4,cfg['hidden']//2),cfg['hidden']]))]
    return {'MLR':[{}],'Ridge':[{'alpha':a} for a in [.01,.1,1.,10.]],'PR':[dict(degree=d,alpha=a) for d in [2,3] for a in [.1,1.]],'SVR':[dict(C=c,epsilon=e) for c in [.1,1.,10.] for e in [.01,.1]],'RBFN':[dict(sigma=s,centers=k) for s in [.25,1.] for k in [8,16]],'GRNN':[dict(sigma=s) for s in [.1,.25,.5,1.]],'RF':[dict(depth=d) for d in [2,4,None]],'GB':[dict(depth=d) for d in [1,2,3]]}[name]
