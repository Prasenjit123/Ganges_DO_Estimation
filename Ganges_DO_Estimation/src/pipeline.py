"""Development fits end in 2022. Test predictions are frozen before outcomes are scored."""
from pathlib import Path
import json,hashlib,platform,sys,time
import numpy as np
import pandas as pd
import torch, sklearn, scipy
from .data import KEY,STATES,read_data,fold
from .models import MODELS,MEMBERS,grid,fit_predict
from .calibration import rules,identity,fit,apply,choose,forward_predictions,score
from .reporting import summaries,statistics,station_intervals,environmental,plot_results

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,value): Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def predictions(d,cfg,name,hp,end,years,offset=0,include_train=False):
    X,meta,sy,pp=fold(d,cfg,end,range(cfg['train_start'],max(years)+1)); tr=meta.Year<=end
    target=sy.transform(meta.loc[tr,['DO']].to_numpy()).ravel(); want=meta.Year.isin(years)|(tr if include_train else False)
    outputs=[]; times=[]
    for seed in cfg['seeds']:
        seed+=offset
        p,t=fit_predict(name,X[tr],target,X[want],cfg,hp,seed); r=meta.loc[want].copy(); r['pred']=sy.inverse_transform(p.reshape(-1,1)).ravel(); r['Seed']=seed; outputs.append(r)
        times.append(dict(Model=name,Seed=seed,train_end=end,n_train=int(tr.sum()),n_pred=int(want.sum()),**t))
    return pd.concat(outputs,ignore_index=True),times,pp

def oof(d,cfg,name,hp):
    out=[]
    for y in range(cfg['development_start'],cfg['validation_year']+1):
        r,_,_=predictions(d,cfg,name,hp,y-1,[y]); out.append(r)
    return pd.concat(out,ignore_index=True)

def ensmean(frames):
    d=pd.concat(frames); z=d.groupby(KEY+['Seed'],as_index=False).agg(DO=('DO','first'),pred=('pred','mean')); return z

def historical(d,cfg):
    out=[]
    for y in [cfg['validation_year'],cfg['test_year']]:
        old=d[(d.Year<y)&(d.Year>=cfg['development_start'])]; current=d.loc[d.Year==y,KEY+['DO']].copy()
        for name,cols,subset in [('Regional extrema mean',['Extrema_Type'],old),('Station-category mean',['Station_Code','Extrema_Type'],old),('Persistence',['Station_Code','Extrema_Type'],old[old.Year==y-1])]:
            p=subset.groupby(cols).DO.mean().rename('pred').reset_index(); a=current.merge(p,on=cols,how='left',validate='many_to_one')
            if a.pred.isna().any(): raise ValueError(f'Missing history for {name}')
            for seed in cfg['seeds']:
                b=a.copy(); b['Seed']=seed+cfg['final_seed_offset']; b['Model']=name; out.append(b)
    return pd.concat(out,ignore_index=True)

def label(d,name,state,cfg,split=None):
    a=d.copy(); a['State']=state; a['Model']=name
    a['Split']=split if split else np.where(a.Year<=cfg['train_end'],'train',np.where(a.Year==cfg['validation_year'],'validation','test'))
    return a

def run_development(root,cfg,out):
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=False); data=root/cfg['dataset']; d=read_data(data,cfg,True)
    if cfg['validation_year']!=cfg['train_end']+1 or cfg['test_year']!=cfg['validation_year']+1: raise ValueError('Expected consecutive temporal partitions')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True,warn_only=True)
    frames=[]; oofs=[]; candidate_rows=[]; timings=[]; config={}; prep={}; finalpred={}
    val=cfg['validation_year']; end=cfg['train_end']; test=cfg['test_year']
    for state in STATES:
        print('Developing',state,flush=True); s=d[d.State==state]; config[state]={}; finals={}; best_scores={}
        for name in MODELS:
            best=float('inf'); selected=None
            for hp in grid(name,cfg):
                p,_,_=predictions(s,cfg,name,hp,end,[val]); mse=float(np.mean((p.DO-p.pred)**2)); candidate_rows.append(dict(State=state,Model=name,stage='validation',configuration=json.dumps(hp),MSE=mse))
                if mse<best: best,selected=mse,hp
            best_scores[name]=best; config[state][name]=selected
            p,t,pp=predictions(s,cfg,name,selected,end,[val,test],cfg['final_seed_offset'],True); finals[name]=p; timings.extend([dict(State=state,**a) for a in t]); frames.append(label(p,name,state,cfg)); prep[state]=pp
        best_name=min(best_scores,key=best_scores.get); config[state]['best_individual_validation']=best_name
        # Ensemble members are compared on the same final seed set and observation keys.
        frames.append(label(ensmean([finals[n] for n in MEMBERS]),'ENS-Mean',state,cfg))
        preliminary=[identity(),dict(bias=.5,slope='identity',penalty=0.,kappa=None),dict(bias=1.,slope='separate',penalty=1.,kappa=None)]
        best=float('inf'); best_oof=None; best_hp=None
        for hp in grid('SA-CRE',cfg):
            o=oof(s,cfg,'SA-CRE',hp)
            for rule in preliminary:
                mse=score(o,rule); candidate_rows.append(dict(State=state,Model='SA-CRE',stage='forward_OOF_preliminary',configuration=json.dumps(dict(network=hp,rule=rule)),MSE=mse))
                if mse<best: best,best_hp,best_oof=mse,hp,o
        rlist=rules(cfg); selected,ss=choose(best_oof,rlist)
        for r,mse in zip(rlist,ss): candidate_rows.append(dict(State=state,Model='SA-CRE',stage='forward_OOF_calibration',configuration=json.dumps(r),MSE=mse))
        p,t,pp=predictions(s,cfg,'SA-CRE',best_hp,end,[val,test],cfg['final_seed_offset'],True); timings.extend([dict(State=state,**a) for a in t]); prep[state]=pp
        config[state]['SA-CRE']={'network':best_hp,'rule':selected,'coefficients':fit(best_oof,selected)}
        oofs.append(label(best_oof,'SA-CRE raw OOF',state,cfg,'development_OOF'))
        def calibrated(name,p,o,rule):
            # The validation prediction is from earlier OOF years only; test uses all OOF <=2023.
            coef=fit(o,rule); final=p[p.Year==test].copy(); final['pred']=apply(final,coef)
            v=p[p.Year==val].copy(); v['pred']=apply(v,fit(o[o.Year<val],rule))
            frames.append(label(pd.concat([v,final],ignore_index=True),name,state,cfg))
            return coef
        calibrated('SA-CRE',p,best_oof,selected)
        calibrated('SA-CRE affine only',p,best_oof,dict(selected,kappa=None))
        calibrated('SA-CRE bias only',p,best_oof,dict(selected,slope='identity',penalty=0.,kappa=None))
        frames.append(label(p,'SA-CRE raw ensemble',state,cfg))
        # beta=0 is an independently optimized equal mean with the same architecture and epochs.
        p0,t0,_=predictions(s,cfg,'SA-CRE',dict(best_hp,beta=0.),end,[val,test],cfg['final_seed_offset'],True); frames.append(label(p0,'SA-CRE beta=0 raw',state,cfg)); timings.extend([dict(State=state,**dict(t,Model='SA-CRE beta=0 raw')) for t in t0])
        for name in ['MLR','Ridge']+([best_name] if best_name not in ['MLR','Ridge'] else []):
            o=oof(s,cfg,name,config[state][name]); rule,ss=choose(o,rlist); calname=name+' calibrated'; coef=calibrated(calname,finals[name],o,rule); config[state][calname]={'rule':rule,'coefficients':coef}; oofs.append(label(o,name+' raw OOF',state,cfg,'development_OOF'))
            for r,mse in zip(rlist,ss): candidate_rows.append(dict(State=state,Model=calname,stage='forward_OOF_calibration',configuration=json.dumps(r),MSE=mse))
        hist=historical(s,cfg); hist['State']=state; hist['Split']=np.where(hist.Year==val,'validation','test'); frames.append(hist)
        print('Finished',state,flush=True)
    allp=pd.concat(frames,ignore_index=True); oofp=pd.concat(oofs,ignore_index=True); dev=allp[allp.Split!='test'].copy(); blind=allp[allp.Split=='test'].drop(columns='DO')
    # Strictly verify that each output covers the same unique evaluation keys for every repetition.
    for (s,m,seed),g in blind.groupby(['State','Model','Seed']):
        n=len(d[(d.State==s)&(d.Year==test)])
        if len(g)!=n or g.duplicated(KEY).any(): raise ValueError(f'Incomplete test predictions {s} {m} {seed}')
    dev.to_csv(out/'development_predictions.csv',index=False); oofp.to_csv(out/'oof_predictions.csv',index=False); blind.to_csv(out/'frozen_test_predictions.csv',index=False)
    a,b=summaries(dev); a.to_csv(out/'development_metrics_by_seed.csv',index=False); b.to_csv(out/'development_summary.csv',index=False)
    pd.DataFrame(candidate_rows).to_csv(out/'configuration_search.csv',index=False); pd.DataFrame(timings).to_csv(out/'complexity.csv',index=False)
    dump(out/'selected_configurations.json',config); dump(out/'preprocessing.json',prep); dump(out/'experiment_config.json',cfg)
    files=['selected_configurations.json','preprocessing.json','experiment_config.json','frozen_test_predictions.csv','development_predictions.csv','oof_predictions.csv','configuration_search.csv','complexity.csv','development_metrics_by_seed.csv','development_summary.csv']
    codefiles=sorted(list((root/'src').glob('*.py'))+[root/'run_pipeline.py']); dump(out/'freeze_manifest.json',{'dataset_sha256':sha(data),'files':{f:sha(out/f) for f in files},'code':{str(f.relative_to(root)):sha(f) for f in codefiles},'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'cuda':torch.cuda.is_available(),'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() and cfg['device']!='cpu' else 'CPU'},'station_continuity':'unverified unless independently documented by investigator','scope':'predictions frozen; no 2024 DO scores'})
    print('Frozen predictions saved. Review development outputs before test release.',flush=True)

def release_test(root,out):
    root=Path(root); out=Path(out); manifest=json.loads((out/'freeze_manifest.json').read_text()); cfg=json.loads((out/'experiment_config.json').read_text()); data=root/cfg['dataset']
    if (out/'test_summary.csv').exists(): raise FileExistsError('Test already evaluated for this run; do not retune')
    if sha(data)!=manifest['dataset_sha256']: raise ValueError('Dataset changed')
    for f,h in manifest['files'].items():
        if sha(out/f)!=h: raise ValueError('Frozen artifact changed: '+f)
    for f,h in manifest['code'].items():
        if sha(root/f)!=h: raise ValueError('Code changed: '+f)
    pred=pd.read_csv(out/'frozen_test_predictions.csv'); raw=read_data(data,cfg,False); targets=raw[raw.Year==cfg['test_year']][KEY+['State','DO']]; test=pred.merge(targets,on=KEY+['State'],validate='many_to_one')
    if len(test)!=len(pred) or not np.isfinite(test.DO).all(): raise ValueError('Missing test targets')
    a,b=summaries(test); test.to_csv(out/'test_predictions.csv',index=False); a.to_csv(out/'test_metrics_by_seed.csv',index=False); b.to_csv(out/'test_summary.csv',index=False)
    statistics(test).to_csv(out/'station_wilcoxon_holm.csv',index=False); station_intervals(test).to_csv(out/'station_bootstrap.csv',index=False); environmental(test).to_csv(out/'environmental_metrics.csv',index=False); plot_results(test,out/'figures')
    print('Test scores saved. Do not select configurations based on these results.',flush=True)
