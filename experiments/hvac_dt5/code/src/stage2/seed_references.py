"""Collect and identify a separate paired reference for each data replicate."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import subprocess

import numpy as np
import pandas as pd

from src.stage2.dml import NAMES, ROOT
from src.stage2.seed_repeats import SEEDS, SUITE


def command(arguments, log_path):
    with log_path.open('a') as stream:
        subprocess.run(['bash','run_runtime.sh',*arguments],cwd=ROOT,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


def identify(seed, suite=SUITE, run_prefix='linear_seed'):
    name=f'{run_prefix}{seed}'
    folder=suite/name
    source=json.loads((folder/'data.json').read_text())
    config=json.loads((ROOT/'config/full.yaml').read_text())
    config['seed']=seed
    candidates=[dict(id=f'd{day:03d}_09',day_of_year=day,t0_hour=9)
                for trace in source['trajectories']
                for day in range(trace['start_day_of_year'],trace['start_day_of_year']+trace['days'])]
    rng=np.random.default_rng(seed)
    rng.shuffle(candidates)
    config['environments']=candidates
    candidate_path=folder/'reference_candidates.json'
    candidate_path.write_text(json.dumps(config,indent=2)+'\n')
    screen=ROOT/'runs'/f'{name}_reference_screen'
    if not (screen/'screening.csv').exists():
        command(['-u','-m','src.stage1.screen','--config',str(candidate_path),'--out',str(screen),'--jobs','3'],folder/'reference_screen.log')
    screening=pd.read_csv(screen/'screening.csv')
    passed=screening.groupby('env').eligible.all()
    selected=[env for env in candidates if passed.get(env['id'],False)][:15]
    if len(selected)<3:
        # Use the existing verified pre-occupancy dose design on the same dates
        # when daytime conditions provide too few heating-only environments.
        night_doses=next(env['doses'] for env in config['environments'] if 'doses' in env) if any('doses' in env for env in config['environments']) else next(
            env['doses'] for env in json.loads((ROOT/'config/full.yaml').read_text())['environments'] if 'doses' in env)
        early=[dict(id=f"d{env['day_of_year']:03d}_05",day_of_year=env['day_of_year'],t0_hour=5,doses=night_doses) for env in candidates]
        early_config=dict(config,environments=early)
        early_path=folder/'reference_early_candidates.json'
        early_path.write_text(json.dumps(early_config,indent=2)+'\n')
        early_screen=ROOT/'runs'/f'{name}_reference_early_screen'
        if not (early_screen/'screening.csv').exists():
            command(['-u','-m','src.stage1.screen','--config',str(early_path),'--out',str(early_screen),'--jobs','3'],folder/'reference_early_screen.log')
        early_passed=pd.read_csv(early_screen/'screening.csv').groupby('env').eligible.all()
        selected.extend(env for env in early if early_passed.get(env['id'],False))
    if not selected:
        raise ValueError(f'{seed}: no eligible paired environments')
    config['environments']=selected
    config_path=folder/'reference_config.json'
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    run_name=f'{name}_reference'
    reference=ROOT/'runs'/run_name
    if not (reference/'results/reference_candidate.json').exists():
        command(['-u','run_stage1_full.py','--run',run_name,'--config',str(config_path),'--jobs','3'],folder/'reference.log')
    print(f'{seed}: separate reference identified from {len(selected)} environments',flush=True)


def summarize():
    rows,parameters,references=[],[],[]
    for seed in SEEDS:
        reference_path=ROOT/'runs'/f'linear_seed{seed}_reference/results/reference_candidate.json'
        reference=json.loads(reference_path.read_text())
        truth=np.array(reference['theta'])
        env=pd.read_csv(reference_path.parent/'tables/theta_by_environment.csv')
        for j,name in enumerate(NAMES):
            value=env.loc[env.parameter.eq(name),'theta_K_J']
            references.append(dict(seed=seed,parameter=name,reference_K_J=truth[j],
                                   environment_SD_K_J=float(value.std(ddof=1)),environments=reference['environments']))
        for method in ['fixedg_dense30','neural_ode']:
            fit=json.loads((ROOT/'runs'/f'linear_seed{seed}'/'results/fits'/method/'fit.json').read_text())
            theta=np.array(fit['theta_K_J'])
            difference=theta-truth
            rows.append(dict(seed=seed,method=method,L2_K_J=float(np.linalg.norm(difference)),
                             relative_L2_pct=float(100*np.linalg.norm(difference)/np.linalg.norm(truth)),
                             reference_sha256=sha256(reference_path.read_bytes()).hexdigest(),
                             reference_status=reference['status']))
            for name,t,r in zip(NAMES,theta,truth):
                parameters.append(dict(seed=seed,method=method,parameter=name,estimate_K_J=t,
                                       reference_K_J=r,absolute_relative_error_pct=float(100*abs((t-r)/r))))
    table=pd.DataFrame(rows)
    table.to_csv(SUITE/'errors_per_seed_reference.csv',index=False)
    pd.DataFrame(parameters).to_csv(SUITE/'parameters_per_seed_reference.csv',index=False)
    pd.DataFrame(references).to_csv(SUITE/'references_per_seed.csv',index=False)
    table.groupby('method').relative_L2_pct.agg(['mean','std','min','max']).to_csv(SUITE/'summary_per_seed_reference.csv')
    print(table.to_string(index=False),flush=True)


def main():
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(identify,seed) for seed in SEEDS]
        for future in futures:future.result()
    summarize()


if __name__=='__main__':main()
