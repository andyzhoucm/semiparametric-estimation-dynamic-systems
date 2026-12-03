"""Three independent continuous seven-day experiments and matched references."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.stage2.dml import ROOT, NAMES
from src.stage2.seed_repeats import SEEDS
from src.stage2.seed_references import identify

SUITE = ROOT/'runs/linear_seven_days'
PREFIX = 'linear7_seed'


def command(runtime, args, log):
    with log.open('a') as stream:
        subprocess.run(['bash',runtime,'-u',*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def configure():
    SUITE.mkdir(exist_ok=True)
    selections=[]
    for seed,lower,upper in zip(SEEDS,[7,37,349],[20,50,359]):
        name=f'{PREFIX}{seed}'
        directory=SUITE/name
        directory.mkdir(exist_ok=True)
        rng=np.random.default_rng(seed)
        start=int(rng.integers(lower,upper))
        selections.append(dict(seed=seed,start_day=start,record_days=7,run=name))
        cfg=json.loads((ROOT/'config/natural7.yaml').read_text())
        cfg['seed']=seed
        continuous=dict(id=f'd{start:03d}',start_day_of_year=start,days=7,fold=0,disjoint_group=0)
        cfg['trajectories']=[continuous]
        (directory/'continuous.json').write_text(json.dumps(cfg,indent=2)+'\n')
        cfg['trajectories']=[dict(id=f'd{day:03d}',start_day_of_year=day,days=1,fold=i%4,disjoint_group=i%2)
                             for i,day in enumerate(range(start,start+7))]
        (directory/'data.json').write_text(json.dumps(cfg,indent=2)+'\n')
        for filename,source in [('g.json','g_dense.yaml'),('dml.json','fixedg_dense30.yaml')]:
            rc=json.loads((ROOT/'config'/source).read_text())
            rc.update(seed=seed,device='cuda',validation_mode='one_whole_day')
            (directory/filename).write_text(json.dumps(rc,indent=2)+'\n')
    plan=dict(replicates=selections,recording='One uninterrupted seven-day FMU trajectory per seed after three-day warmup',
              split='Calendar-day outer folds; first 30 minutes of each day excluded to avoid overlapping Q histories across days. One training-side day for validation, one-hour purge.',
              stage1='Separately collect paired interventions on eligible dates within each seed block',
              stage2='Original shared-head fixed-G DML and joint Neural ODE MSE, independently trained per seed',
              qualification='Independent nonoverlapping date blocks and initializations, shared deterministic simulator and weather year. Seven recorded days may yield fewer heating samples than the previous experiment.')
    (SUITE/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')


def collect(seed):
    name=f'{PREFIX}{seed}'
    directory=SUITE/name
    raw_run=f'{name}_continuous'
    source=ROOT/'runs'/raw_run
    if not (source/'manifest.json').exists():
        command('run_runtime.sh',['-m','src.stage2.generate','--run',raw_run,'--config',str(directory/'continuous.json'),'--jobs','1'],directory/'generate.log')
    cfg=json.loads((directory/'data.json').read_text())
    target=ROOT/'runs'/name
    if (target/'manifest.json').exists():
        return
    trace=json.loads((directory/'continuous.json').read_text())['trajectories'][0]
    folder=source/'raw'/trace['id']
    observations=pd.read_csv(folder/'observations.csv.gz',float_precision='round_trip')
    intervals=pd.read_csv(folder/'intervals.csv.gz',float_precision='round_trip')
    target.mkdir(exist_ok=True)
    (target/'config.yaml').write_text(json.dumps(cfg,indent=2)+'\n')
    audits=[]
    for day in cfg['trajectories']:
        begin=(day['start_day_of_year']-1)*86400
        end=begin+86400
        out=target/'raw'/day['id']
        out.mkdir(parents=True,exist_ok=True)
        # Preserve the preceding recorded half-hour for dense Z reconstruction.
        obs=observations[observations.time_s.between(begin-1800,end)]
        rows=intervals[intervals.start_s.ge(begin+1800)&intervals.end_s.le(end)]
        obs.to_csv(out/'observations.csv.gz',index=False)
        rows.to_csv(out/'intervals.csv.gz',index=False)
        audit=dict(**day,continuous_source=raw_run,active_heating_rows=int(rows.active_heating.sum()),
                   source_state='Continuous FMU state carried across calendar boundaries; no daily resets')
        (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        audits.append(audit)
    manifest=json.loads((source/'manifest.json').read_text())
    manifest.update(trajectories=7,heating_intervals=sum(a['active_heating_rows'] for a in audits),
                    continuous_source=raw_run,continuous_record_days=7,
                    original_observations_sha256=sha256((folder/'observations.csv.gz').read_bytes()).hexdigest())
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    pd.DataFrame(audits).to_csv(target/'trajectories.csv',index=False)
    print(f'{seed}: seven-day recording prepared, {manifest["heating_intervals"]} heating intervals',flush=True)


def fit(seed):
    name=f'{PREFIX}{seed}'
    folder=SUITE/name
    run=ROOT/'runs'/name
    g=run/'results/nuisance/g_dense30'
    def dml():
        if not (g/'selected_oof.npz').exists():
            command('run_dml_runtime.sh',['-m','src.stage2.g_only','--run',name,'--config',str(folder/'g.json')],folder/'g.log')
        if not (run/'results/fits/fixedg_dense30/fit.json').exists():
            command('run_dml_runtime.sh',['-m','src.stage2.cold_refit','--run',name,'--label','fixedg_dense30',
                    '--config',str(folder/'dml.json'),'--fixed-g',str(g)],folder/'dml.log')
    def mse():
        if not (run/'results/fits/neural_ode/fit.json').exists():
            command('run_dml_runtime.sh',['-m','src.stage2.neural_ode','--run',name,'--config',str(folder/'g.json')],folder/'neural_ode.log')
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(dml),pool.submit(mse)]
        for future in futures:future.result()


def summarize():
    rows,parameters,references=[],[],[]
    for seed in SEEDS:
        name=f'{PREFIX}{seed}'
        reference_path=ROOT/'runs'/f'{name}_reference/results/reference_candidate.json'
        ref=json.loads(reference_path.read_text())
        truth=np.array(ref['theta'])
        env=pd.read_csv(reference_path.parent/'tables/theta_by_environment.csv')
        for param,value in zip(NAMES,truth):
            references.append(dict(seed=seed,parameter=param,reference_K_J=value,
                                   environment_SD_K_J=env.loc[env.parameter.eq(param),'theta_K_J'].std(ddof=1)))
        for method in ['fixedg_dense30','neural_ode']:
            fit=json.loads((ROOT/'runs'/name/'results/fits'/method/'fit.json').read_text())
            theta=np.array(fit['theta_K_J'])
            rows.append(dict(seed=seed,method=method,relative_L2_pct=float(100*np.linalg.norm(theta-truth)/np.linalg.norm(truth)),
                             reference_status=ref['status'],reference_sha256=sha256(reference_path.read_bytes()).hexdigest()))
            for param,t,r in zip(NAMES,theta,truth):
                parameters.append(dict(seed=seed,method=method,parameter=param,estimate_K_J=t,reference_K_J=r,
                                       absolute_relative_error_pct=float(100*abs((t-r)/r))))
    table=pd.DataFrame(rows)
    table.to_csv(SUITE/'errors.csv',index=False)
    pd.DataFrame(parameters).to_csv(SUITE/'parameters.csv',index=False)
    pd.DataFrame(references).to_csv(SUITE/'references.csv',index=False)
    table.groupby('method').relative_L2_pct.agg(['mean','std','min','max']).to_csv(SUITE/'summary.csv')
    print(table.to_string(index=False),flush=True)


def main():
    configure()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(collect,SEEDS))
    with ThreadPoolExecutor(6) as pool:
        futures=[pool.submit(identify,seed,SUITE,PREFIX) for seed in SEEDS]
        futures += [pool.submit(fit,seed) for seed in SEEDS]
        for future in futures:future.result()
    summarize()


if __name__=='__main__':main()
