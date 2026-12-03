"""Parameter errors against independent references covering the daily clock."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import subprocess

import numpy as np
import pandas as pd

from src.stage2.dml import ROOT, NAMES
from src.stage2.seed_repeats import SEEDS


def summarize(reference_suffix='reference24', output_suffix='reference24'):
    suite=ROOT/'runs/linear_seven_days'
    rows,parameters,references,environments=[],[],[],[]
    for seed in SEEDS:
        name=f'linear7_seed{seed}'
        path=ROOT/'runs'/f'{name}_{reference_suffix}/results/reference_candidate.json'
        reference=json.loads(path.read_text())
        truth=np.array(reference['theta'])
        env=pd.read_csv(path.parent/'tables/theta_by_environment.csv')
        config=json.loads((ROOT/'runs'/f'{name}_{reference_suffix}/config.yaml').read_text())
        selected=pd.DataFrame([dict(seed=seed,**{k:e[k] for k in ['id','day_of_year','t0_hour']}) for e in config['environments']])
        environments.append(selected)
        for param,value in zip(NAMES,truth):
            samples=env.loc[env.parameter.eq(param),'theta_K_J']
            references.append(dict(seed=seed,parameter=param,reference_K_J=value,
                                   environment_SD_K_J=float(samples.std(ddof=1)),
                                   environment_CV_pct=float(100*samples.std(ddof=1)/abs(value)),
                                   environments=reference['environments']))
        fit=json.loads((ROOT/'runs'/name/'results/fits/fixedg_dense30/fit.json').read_text())
        theta=np.array(fit['theta_K_J'])
        rows.append(dict(seed=seed,reference_environments=reference['environments'],
                         L2_K_J=float(np.linalg.norm(theta-truth)),
                         relative_L2_pct=float(100*np.linalg.norm(theta-truth)/np.linalg.norm(truth)),
                         reference_sha256=sha256(path.read_bytes()).hexdigest(),reference_status=reference['status']))
        for param,t,r in zip(NAMES,theta,truth):
            parameters.append(dict(seed=seed,parameter=param,reference_K_J=r,estimate_K_J=t,
                                   absolute_relative_error_pct=float(100*abs((t-r)/r))))
    table=pd.DataFrame(rows)
    table.to_csv(suite/f'dml_errors_{output_suffix}.csv',index=False)
    pd.DataFrame(parameters).to_csv(suite/f'dml_parameters_{output_suffix}.csv',index=False)
    pd.DataFrame(references).to_csv(suite/f'references_{output_suffix}.csv',index=False)
    pd.concat(environments).to_csv(suite/f'{output_suffix}_environments.csv',index=False)
    print(table.to_string(index=False),flush=True)


def main():
    def one(seed):
        log=ROOT/'runs/linear_seven_days'/f'linear7_seed{seed}'/'reference24.log'
        with log.open('a') as stream:
            subprocess.run(['bash','run_runtime.sh','-u','-m','src.stage1.hourly_reference','--seed',str(seed),'--jobs','4'],
                           cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(one,seed) for seed in SEEDS]
        for future in futures:future.result()
    summarize()


if __name__=='__main__':main()
