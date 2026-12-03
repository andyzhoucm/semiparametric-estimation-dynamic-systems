"""Populate the archived seven_days collector plan; no simulation."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
for seed in (20261130,20261201,20261202):
 dst=root/'runs/linear_seven_days'/f'linear7_seed{seed}';dst.mkdir(parents=True,exist_ok=True)
 for path in (root/'configs'/f'seed{seed}').glob('*.json'):shutil.copy2(path,dst/path.name)
