"""Run experiments sequentially; stop immediately on error."""
from pathlib import Path
import os
import subprocess
import sys
import json
import importlib.metadata as md
import config as cfg


def main():
    root=Path(__file__).resolve().parent
    env=os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='2'
    for script in sorted((root/'experiments').glob('[0-9][0-9]_*.py')):
        print('\n===',script.name,'===',flush=True)
        subprocess.run([sys.executable,str(script)],cwd=root,env=env,check=True)
    versions={name:md.version(name) for name in ['numpy','pandas','scipy','scikit-learn','matplotlib','joblib']}
    (cfg.RESULTS/'environment.json').write_text(json.dumps({'python':sys.version,'packages':versions},indent=2),encoding='utf-8')
    print('\nDONE:',cfg.RESULTS)

if __name__=='__main__':main()
