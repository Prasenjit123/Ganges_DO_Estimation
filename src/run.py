from core import load,KEY,DATA,cutoff
from sacre_v33 import NAME,estimate
from report33 import score
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
out=root/'results'
out.mkdir(exist_ok=True)
assert sha256((root/'data'/DATA).read_bytes()).hexdigest()=='097ddd1b943e375236765fdd289e50c45b7f0514206239defafaaa34212650d8'
raw,alt=load()
tables=[]
decisions=[]
for t in range(2017,2025):
    p=estimate(raw,t)
    q=estimate(alt,t) if t>=2020 else p
    parts=[p,q[q.Model==NAME].assign(Model='v3.3 BDL forward fill')]
    # Sequential diagnostic limited to the two final switches. All seeds pooled.
    choices={}
    for ep in ['MAX_MIN','MIN_MAX']:
        choice='SA-CRE v3.1'
        if tables:
            past=pd.concat(tables)
            past=past[(past.Year<=cutoff(t)) & (past.Extrema_Type==ep) & past.Model.isin([NAME,choice])]
            past=past.merge(raw.loc[raw.Year<=cutoff(t),KEY+['DO']],on=KEY,validate='many_to_one')
            err=past.pred-past.DO
            loss=past.assign(loss=err**2).groupby('Model').loss.mean()
            if loss[NAME]<loss[choice]:choice=NAME
        choices[ep]=choice
        decisions.append([t,cutoff(t),ep,choice])
    parts.append(p[p.Model==p.Extrema_Type.map(choices)].assign(Model='Sequential switches'))
    tables.append(pd.concat(parts,ignore_index=True))
    print('Completed',t,flush=True)
p=pd.concat(tables,ignore_index=True)
assert not p.duplicated(KEY+['Model','Seed']).any()
assert p.groupby('Model').size().eq(2560).all()
p.to_csv(out/'predictions.csv',index=False)
pd.DataFrame(decisions,columns=['Year','Cutoff','Endpoint','Selected']).to_csv(out/'switches.csv',index=False)
score(p,raw,out)
