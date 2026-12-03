"""Independent weather-block replicates for shared-head DML and Neural ODE."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.stage2.dml import NAMES, ROOT

SEEDS = [20261130,20261201,20261202]
SUITE = ROOT/'runs/linear_seed_repeats'


def configure():
    SUITE.mkdir(exist_ok=False)
    # Three-day blocks plus a three-day warmup. Disjoint six-day envelopes
    # prevent record or warmup sharing between any two replicate trajectories.
    candidates = np.array(list(range(7,98,6))+list(range(310,363,6)))
    allocation = np.random.default_rng(20261129).permutation(candidates)
    groups = np.array_split(allocation,3)
    selections=[]
    for seed,days in zip(SEEDS,groups):
        rng = np.random.default_rng(seed)
        days = rng.permutation(days)
        name = f'linear_seed{seed}'
        directory = SUITE/name
        directory.mkdir()
        config=json.loads((ROOT/'config/natural7.yaml').read_text())
        config['seed']=seed
        config['trajectories']=[dict(id=f'd{int(day):03d}',start_day_of_year=int(day),days=3,
                                     fold=i%4,disjoint_group=i%2) for i,day in enumerate(days)]
        (directory/'data.json').write_text(json.dumps(config,indent=2)+'\n')
        g=json.loads((ROOT/'config/g_dense.yaml').read_text())
        g.update(seed=seed,device='cuda')
        (directory/'g.json').write_text(json.dumps(g,indent=2)+'\n')
        dml=json.loads((ROOT/'config/fixedg_dense30.yaml').read_text())
        dml.update(seed=seed,device='cuda')
        (directory/'dml.json').write_text(json.dumps(dml,indent=2)+'\n')
        selections.append(dict(seed=seed,run=name,days=sorted(map(int,days))))
    plan=dict(seeds=SEEDS,replicates=selections,data_sampling='Independent seeded allocation of globally disjoint six-day warmup+record envelopes',
              source='Same deterministic BESTEST Air simulator and typical weather year',
              qualification='Distinct trajectories and independently initialized models. Shared simulator/weather year limits statistical independence claims.',
              DML='Original shared-head dense G candidate selection, fixed G and cold epsilon each round',
              MSE='Joint Neural ODE structure plus neural background, 300-second shooting, 5-second Heun integration')
    (SUITE/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')


def collect():
    def one(seed):
        name=f'linear_seed{seed}'
        folder=SUITE/name
        with (folder/'generate.log').open('a') as log:
            subprocess.run(['bash','run_runtime.sh','-u','-m','src.stage2.generate','--run',name,
                            '--config',str(folder/'data.json'),'--jobs','3'],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f'{name} data collected',flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one,SEEDS))


def run_command(arguments, log):
    with log.open('a') as stream:
        subprocess.run(['bash','run_dml_runtime.sh','-u',*arguments],cwd=ROOT,
                       stdout=stream,stderr=subprocess.STDOUT,check=True)


def fit_one(seed):
    name=f'linear_seed{seed}'
    folder=SUITE/name
    run=ROOT/'runs'/name
    nuisance=run/'results/nuisance/g_dense30'
    def dml():
        if not (nuisance/'selected_oof.npz').exists():
            run_command(['-m','src.stage2.g_only','--run',name,'--config',str(folder/'g.json')],folder/'g.log')
        if not (run/'results/fits/fixedg_dense30/fit.json').exists():
            run_command(['-m','src.stage2.cold_refit','--run',name,'--label','fixedg_dense30',
                         '--config',str(folder/'dml.json'),'--fixed-g',str(nuisance)],folder/'dml.log')
        run_command(['-m','src.stage2.cold_evaluate','--run',name,'--label','fixedg_dense30'],folder/'dml_evaluate.log')
    def neural():
        if not (run/'results/fits/neural_ode/fit.json').exists():
            run_command(['-m','src.stage2.neural_ode','--run',name,'--config',str(folder/'g.json')],folder/'neural_ode.log')
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(dml),pool.submit(neural)]
        for future in futures:
            future.result()
    print(f'{name} both methods complete',flush=True)


def summarize():
    ref=np.array(json.loads((ROOT/'runs/full7/results/reference.json').read_text())['theta'])
    rows,components=[],[]
    for seed in SEEDS:
        for method in ['fixedg_dense30','neural_ode']:
            path=ROOT/'runs'/f'linear_seed{seed}'/'results/fits'/method/'fit.json'
            fit=json.loads(path.read_text())
            theta=np.array(fit['theta_K_J'])
            difference=theta-ref
            relative=np.abs(difference/ref)
            rows.append(dict(seed=seed,method=method,L2_K_J=float(np.linalg.norm(difference)),
                             relative_L2_pct=float(100*np.linalg.norm(difference)/np.linalg.norm(ref)),
                             component_relative_RMS_pct=float(100*np.sqrt(np.mean(relative**2)))))
            for name,t,r,d,e in zip(NAMES,theta,ref,difference,relative):
                components.append(dict(seed=seed,method=method,parameter=name,estimate_K_J=t,
                                       reference_K_J=r,difference_K_J=d,absolute_relative_error_pct=100*e))
    table=pd.DataFrame(rows)
    table.to_csv(SUITE/'errors.csv',index=False)
    pd.DataFrame(components).to_csv(SUITE/'parameters.csv',index=False)
    table.groupby('method').relative_L2_pct.agg(['mean','std','min','max']).to_csv(SUITE/'error_summary.csv')
    print(table.to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['configure','collect','fit','summarize'])
    args=parser.parse_args()
    if args.action=='configure':configure()
    elif args.action=='collect':collect()
    elif args.action=='summarize':summarize()
    else:
        # Three data replicates run concurrently. Each uses at most two CUDA
        # nuisance workers plus one Neural ODE worker on the available 8GB GPU.
        with ThreadPoolExecutor(3) as pool:
            futures=[pool.submit(fit_one,seed) for seed in SEEDS]
            for future in futures:future.result()
        summarize()


if __name__=='__main__':main()
