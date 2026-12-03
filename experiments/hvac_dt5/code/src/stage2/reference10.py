"""Collect ten already screened environments per seed and summarize DML errors."""
from concurrent.futures import ThreadPoolExecutor
import subprocess

from src.stage2.dml import ROOT
from src.stage2.seed_repeats import SEEDS
from src.stage2.hourly_reference_summary import summarize


def one(seed):
    folder=ROOT/'runs/linear_seven_days'/f'linear7_seed{seed}'
    result=ROOT/'runs'/f'linear7_seed{seed}_reference10/results/reference_candidate.json'
    if result.exists():
        return
    with (folder/'reference10.log').open('a') as stream:
        subprocess.run(['bash','run_runtime.sh','-u','run_stage1_full.py',
                        '--run',f'linear7_seed{seed}_reference10','--config',str(folder/'reference10_config.json'),
                        '--jobs','4'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print(f'{seed}: ten environments complete',flush=True)


def main():
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(one,seed) for seed in SEEDS]
        for future in futures:future.result()
    summarize('reference10','reference10')


if __name__=='__main__':main()
