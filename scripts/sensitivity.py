"""Development-only controlled comparisons; never reads 2024 DO for scoring."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import read_data,STATES
from src.pipeline import predictions,oof
from src.calibration import fit,apply
from src.reporting import metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True,help='Completed full development run'); p.add_argument('--out',required=True); p.add_argument('--loso',action='store_true',help='Also run leave-one-station-out 2023 development diagnostics'); a=p.parse_args()
    run=Path(a.run); out=Path(a.out); out.mkdir(parents=True,exist_ok=False); cfg=json.loads((run/'experiment_config.json').read_text()); chosen=json.loads((run/'selected_configurations.json').read_text());
    if cfg.get('smoke'): raise ValueError('Use a full development run')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True,warn_only=True)
    raw=read_data(ROOT/cfg['dataset'],cfg,True); raw=raw[raw.Year<=cfg['validation_year']]; rows=[]; pred=[]
    variants=[(f'lag_{n}',dict(sequence_length=n)) for n in [1,2,3,4]]+ [('no_IQR',dict(iqr_replace=False)),('joint_extrema',dict(representation='joint')),('five_predictors',dict(predictors=['Temperature','pH','EC','BOD','TC']))]
    # Same eligible target years for every variant; earlier years still serve as lag context.
    common=max(cfg['train_start']+3,cfg.get('min_target_year',0)); val=cfg['validation_year']
    for state in STATES:
        d=raw[raw.State==state]; hp=chosen[state]['SA-CRE']['network']; rule=chosen[state]['SA-CRE']['rule']
        for name,change in variants:
            c=dict(cfg,min_target_year=common,development_start=max(common+1,cfg['development_start']),**{}) ; c.update(change)
            for model in ['SA-CRE','Ridge']:
                h=hp if model=='SA-CRE' else chosen[state]['Ridge']; r=rule if model=='SA-CRE' else chosen[state]['Ridge calibrated']['rule']; o=oof(d,c,model,h); v,_,_=predictions(d,c,model,h,c['train_end'],[val],c['final_seed_offset']); v['pred']=apply(v,fit(o[o.Year<val],r)); v['State']=state; v['Variant']=name; v['Model']=model; pred.append(v)
                for seed,g in v.groupby('Seed'): rows.append(dict(State=state,Variant=name,Model=model,Seed=seed,**metrics(g.DO,g.pred)))
        if a.loso:
            # Keep held station completely out of train and calibration, including feature scaler.
            # Add held station only at validation year and lag context; mark its outcomes unavailable for training.
            # Fit/predict utility uses station filters, so implement independent train/eval arrays below.
            from src.data import fold,source_features,KEY
            from src.models import fit_predict
            from sklearn.preprocessing import MinMaxScaler
            for held in sorted(d.Station_Code.unique()):
                train=d[d.Station_Code!=held]; heldrows=d[d.Station_Code==held]; c=dict(cfg,min_target_year=common,development_start=max(common+1,cfg['development_start']))
                X,meta,sy,pp=fold(train,c,c['train_end'],range(c['train_start'],val+1)); tr=meta.Year<=c['train_end']; y=sy.transform(meta.loc[tr,['DO']].to_numpy()).ravel()
                f,cols=source_features(heldrows,c); vals=f[cols].to_numpy(float)
                if c['iqr_replace']: vals=np.where((vals<np.array(pp['lower']))|(vals>np.array(pp['upper'])),np.array(pp['median']),vals)
                lo=np.array(pp['scaler_min']); span=np.array(pp['scaler_max'])-lo; vals=(vals-lo)/np.where(span==0,1,span); lookup={tuple(k):v for k,v in zip(f[KEY].itertuples(index=False,name=None),vals)}
                hv=heldrows.loc[heldrows.Year==val,KEY+['DO']].copy(); xx=np.stack([np.stack([lookup[(r.Station_Code,t,r.Extrema_Type)] for t in range(val-c['sequence_length']+1,val+1)]) for r in hv.itertuples(index=False)]).astype(np.float32)
                o=oof(train,c,'SA-CRE',hp); coef=fit(o[o.Year<val],rule)
                for seed in c['seeds']:
                    seed+=c['final_seed_offset']; p,_=fit_predict('SA-CRE',X[tr],y,xx,c,hp,seed); v=hv.copy(); v['pred']=sy.inverse_transform(p.reshape(-1,1)).ravel(); v['pred']=apply(v,coef); v['State']=state; v['Variant']='LOSO_2023'; v['Model']='SA-CRE'; v['Seed']=seed; pred.append(v)
    df=pd.concat(pred,ignore_index=True); df.to_csv(out/'development_sensitivity_predictions.csv',index=False); pd.DataFrame(rows).to_csv(out/'development_sensitivity_metrics.csv',index=False)
    if a.loso:
        v=df[df.Variant=='LOSO_2023']; rr=[dict(State=s,Seed=seed,**metrics(g.DO,g.pred)) for (s,seed),g in v.groupby(['State','Seed'])]; pd.DataFrame(rr).to_csv(out/'loso_2023_metrics.csv',index=False)
    print('Development-only diagnostics complete; 2024 outcomes not scored.')
if __name__=='__main__': main()
