"""Repeat the study in an isolated folder and compare against the release tables."""
import os
import sys
import shutil
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

def main():
    work = ROOT / 'reproduction'
    work.mkdir(exist_ok=True)
    for folder in ['src','reference','data']:
        shutil.copytree(ROOT / folder,work / folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE',None)
    for script in ['run.py','explore.py','verify.py']:
        job=subprocess.run([sys.executable,'-u',str(work/'src'/script)],cwd=work,env=env,
                           stdout=subprocess.PIPE,text=True)
        print(job.stdout,flush=True)
        job.check_returncode()
        if script=='verify.py':
            (work/'results'/'checks.txt').write_text(job.stdout,encoding='utf-8')
    for path in sorted((ROOT/'results').glob('*.csv')):
        a,b=[pd.read_csv(p) for p in [path,work/'results'/path.name]]
        if path.name=='screen.csv':
            a,b=[df.sort_values(['Endpoint','Family','Candidate']).reset_index(drop=True) for df in (a,b)]
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-8,rtol=1e-8)
        print('Matched',path.name)
    print('Reproduction complete. See reproduction/results/.')

if __name__=='__main__':
    main()
