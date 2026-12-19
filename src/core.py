from pathlib import Path
import numpy as np, pandas as pd
from sacre_v31 import DATA,KEY,SEEDS,EXTREMA,PRIMARY,predict,prepare
ROOT=Path(__file__).resolve().parent
def cutoff(t): return min(t-1,2022)
def load():
    raw=pd.read_csv(ROOT.parent/"data"/DATA)
    flag=raw.BOD.eq('BDL')
    assert flag.sum()==1
    alt=raw.copy()
    alt['BOD']=pd.to_numeric(alt.BOD,errors='coerce')
    alt=alt.sort_values('Year')
    alt['BOD']=alt.groupby(['Station_Code','Extrema_Type']).BOD.ffill()
    raw['BOD']=pd.to_numeric(raw.BOD.replace({'BDL':'0'}))
    return raw,alt
def mask(raw,t):
    d=raw.loc[raw.Year<=t].copy()
    d.loc[d.Year==t,'DO']=np.nan
    return d
