#!/usr/bin/env python3
import argparse,json
from pathlib import Path
from src.pipeline import run_development,release_test
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description='Ganges DO temporal estimation experiments'); p.add_argument('stage',choices=['develop','test']); p.add_argument('--config',default='configs/experiment.json'); p.add_argument('--out',required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--acknowledge-station-review',action='store_true'); a=p.parse_args()
    if a.stage=='develop':
        cfg=json.loads((ROOT/a.config).read_text())
        if a.smoke:
            cfg.update(seeds=[42],epoch_grid=[1],beta_grid=[0.],hidden=4,development_start=2022,bias_grid=[0.],slope_grid=[['identity',0.]],station_grid=[None],device='cpu',smoke=True)
        run_development(ROOT,cfg,Path(a.out))
    else:
        if a.smoke: p.error('Smoke runs cannot release real test scores')
        if not a.acknowledge_station_review: p.error('Review station provenance, document decisions, freeze exclusions, then explicitly acknowledge before testing.')
        cfg=json.loads((Path(a.out)/'experiment_config.json').read_text())
        if cfg.get('smoke'): p.error('Smoke runs are not research runs; use a new full development run')
        release_test(ROOT,Path(a.out))
if __name__=='__main__': main()
