import sys,json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import read_data,fold,KEY,STATES
cfg=json.loads((ROOT/'configs/experiment.json').read_text()); p=ROOT/cfg['dataset']; d=read_data(p,cfg,True)
assert len(d)==384 and d.Station_Code.nunique()==16
assert d.groupby(['Station_Code','Year']).size().eq(2).all()
assert set(d.Year)==set(range(2013,2025))
assert d.loc[d.Year==2024,'DO'].isna().all()
for state,expected in zip(STATES,[(90,10,10),(90,10,10),(108,12,12)]):
    s=d[d.State==state]; X,m,sy,_=fold(s,cfg,2022,range(2013,2025)); n=(int((m.Year<=2022).sum()),int((m.Year==2023).sum()),int((m.Year==2024).sum())); assert n==expected and X.shape[1:]==(2,4); print(state,n)
print('PASS: structure, station-specific sequence counts, test DO masking. No geographical verification implied.')
print('SHA256:',hashlib.sha256(p.read_bytes()).hexdigest())
