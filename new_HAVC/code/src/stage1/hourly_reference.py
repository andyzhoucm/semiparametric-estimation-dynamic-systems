"""Screen all 24 hours on every replicate date, then collect balanced references."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.stage1.collect import ROOT, load_config
from src.stage1.screen import screen_one
from src.simulator.boptest import simulate


def screen_environment(config, environment, out):
    record_path = out/f"{environment['id']}.json"
    if record_path.exists():
        saved=json.loads(record_path.read_text())
        if saved.get('screen_version') == 3:
            return saved
    fmu = (ROOT/config['fmu']).resolve()
    frame,_,audit = simulate(fmu,environment,5,config,None,None,out/f"{environment['id']}_baseline.log")
    eligible = (audit['max_cooling_W'] <= config['validation']['cooling_W']
                and audit['min_Q_W'] >= -config['validation']['cooling_W'])
    result = dict(environment=environment,baseline_eligible=bool(eligible),eligible=False,screen_version=3,
                  baseline_max_cooling_W=float(audit['max_cooling_W']),baseline_min_Q_W=float(audit['min_Q_W']))
    if eligible:
        # Fix doses from the default path before seeing any paired fit outcomes.
        # This ensures the pulse air is warmer than the observed room across
        # both occupied and unoccupied hours, with four separate intensities.
        room_max_C = float(frame.room_K.max()-273.15)
        doses = [dict(id=name,fan=fan,supply_C=room_max_C+offset)
                 for name,fan,offset in [('low',.29,1.),('medium',.35,2.),('high',.42,3.),('fan_high',.42,1.5)]]
        environment = dict(environment,doses=doses)
        checks = list(screen_one(config,environment,out))
        result.update(environment=environment,eligible=all(row['eligible'] for row in checks),checks=checks,
                      dose_rule='baseline maximum room C plus 1/2/3/1.5 K, fans .29/.35/.42/.42')
    record_path.write_text(json.dumps(result,indent=2)+'\n')
    print(f"{environment['id']}: eligible={result['eligible']}",flush=True)
    return result


def identify(seed, suite, jobs):
    name = f'linear7_seed{seed}'
    folder = suite/name
    cfg = json.loads((ROOT/'config/full.yaml').read_text())
    cfg['seed'] = seed
    # FMU algebraic tails around zero reach 1e-4 W after overrides. Record a
    # milliwatt tolerance, while continuing to reject material cooling power.
    cfg['validation']['cooling_W'] = .001
    data = json.loads((folder/'data.json').read_text())
    days = sorted({day for trace in data['trajectories']
                   for day in range(trace['start_day_of_year'],trace['start_day_of_year']+trace['days'])})
    candidates = [dict(id=f'd{day:03d}_{hour:02d}',day_of_year=day,t0_hour=hour)
                  for day in days for hour in range(24)]
    out = ROOT/'runs'/f'{name}_reference24_screen'
    out.mkdir(parents=True,exist_ok=True)
    candidate_config = dict(cfg,environments=candidates)
    (out/'config.json').write_text(json.dumps(candidate_config,indent=2)+'\n')
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(lambda env:screen_environment(cfg,env,out),candidates))
    eligible = [record['environment'] for record in results if record['eligible']]
    rng = np.random.default_rng(seed)
    selected = []
    date_counts = {day:0 for day in days}
    # One environment per feasible hour, balancing dates across selections.
    for hour in range(24):
        choices = [env for env in eligible if env['t0_hour']==hour]
        rng.shuffle(choices)
        if choices:
            env = min(choices,key=lambda e:date_counts[e['day_of_year']])
            selected.append(env)
            date_counts[env['day_of_year']] += 1
    if len(selected)<10:
        raise ValueError(f'{seed}: only {len(selected)} feasible hours after screening all 168 candidates')
    cfg['environments'] = selected
    config_path = folder/'reference24_config.json'
    config_path.write_text(json.dumps(cfg,indent=2)+'\n')
    pd.DataFrame([dict(seed=seed,**{k:env[k] for k in ['id','day_of_year','t0_hour']}) for env in selected]).to_csv(folder/'reference24_environments.csv',index=False)
    pd.DataFrame([dict(environment=r['environment']['id'],day=r['environment']['day_of_year'],hour=r['environment']['t0_hour'],
                       baseline_eligible=r['baseline_eligible'],eligible=r['eligible']) for r in results]).to_csv(out/'screening_summary.csv',index=False)
    print(f'{seed}: selected {len(selected)} distinct hours {sorted(e["t0_hour"] for e in selected)}',flush=True)
    with (folder/'reference24_collect.log').open('a') as log:
        subprocess.run([sys.executable,'-u','run_stage1_full.py','--run',f'{name}_reference24',
                        '--config',str(config_path),'--jobs',str(jobs)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    identify(args.seed,ROOT/'runs/linear_seven_days',args.jobs)


if __name__=='__main__':main()
