from models import *
from core import load,pd
raw=load()[0]
Y=raw.query('Year>=2017').sort_values(['Year','Station_Code','Extrema_Type']).DO.values.reshape(8,16,2)
base=pd.read_csv('reference/reference.csv').query("Model=='SA-CRE v3.1'").groupby(['Year','Station_Code','Extrema_Type']).pred.mean().values.reshape(Y.shape)
D=[candidates(raw,t) for t in range(2017,2025)]
pred={k:np.stack([v[k] for v in D]) for k in D[0]}
from refine import refine
R=[refine(raw,t,base[t-2017]) for t in range(2017,2025)]
rp={k:np.stack([v[k] for v in R]) for k in R[0]}
rows=[]
for group,collection in [('ridge',pred),('refinement',rp),('half blend',{k:(v+base)/2 for k,v in rp.items()}),('reference',{'v3.1':base})]:
 for k,v in collection.items():
  for e,ep in enumerate(['Minimum','Maximum']):
   a=(v-Y)[:,:,e]
   rows.append([group,k,ep,*[float(m) for x in [a[:6],a[6:],a[-1]] for m in [np.mean(x*x)**.5,np.abs(x).mean()]]])
s=pd.DataFrame(rows,columns=['Family','Candidate','Endpoint','Development_RMSE','Development_MAE','Recent_RMSE','Recent_MAE','2024_RMSE','2024_MAE'])
s['Development_sum']=s.Development_RMSE+s.Development_MAE
s.sort_values(['Endpoint','Development_sum']).to_csv('results/screen.csv',index=False)
print(s.groupby('Endpoint').size())
