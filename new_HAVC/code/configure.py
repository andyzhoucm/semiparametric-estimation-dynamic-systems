"""Prepare portable configs only; never starts simulation or training."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--fmu',required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
root=Path(__file__).resolve().parent
for folder in (root/'configs').glob('seed*'):
 for path in folder.glob('*.json'):
  cfg=json.loads(path.read_text())
  if 'fmu' in cfg:cfg['fmu']=str(Path(a.fmu).resolve())
  if 'device' in cfg:cfg['device']=a.device
  path.write_text(json.dumps(cfg,indent=2)+'\n')
print('Configured FMU and device; no experiments started.')

# Install compact archived references for the historical evaluator paths.
import shutil
for folder in (root/'configs').glob('seed*'):
 seed=folder.name[4:]
 target=root/'runs'/f'linear7_seed{seed}_reference10/results'
 target.mkdir(parents=True,exist_ok=True)
 shutil.copy2(folder/'reference_candidate.json',target/'reference_candidate.json')
