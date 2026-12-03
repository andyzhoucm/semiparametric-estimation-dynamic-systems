"""Preflight real weather contexts for heating with the baseline and pulse extremes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import pandas as pd

from src.stage1.collect import ROOT, load_config
from src.simulator.boptest import command_values, inspect, simulate


def screen_one(cfg, env, out):
    fmu = (ROOT / cfg["fmu"]).resolve()
    meta = inspect(fmu)
    doses = env.get("doses", cfg["doses"])
    scenarios = [("baseline", None, None)] + [
        (f"{dose['id']}_{start}", dose, (start, stop)) for dose in (doses[0], doses[2])
        for start, stop in ((-1800, -1200), (-1200, -600), (-600, -300), (-60, 0))]
    for label, dose, pulse in scenarios:
        cmd = command_values(dose, meta) if dose else None
        frame, _, result = simulate(fmu, env, cfg["primary_step_s"], cfg, cmd, pulse, out / f"{env['id']}_{label}.log")
        t0 = frame.loc[frame.relative_s.eq(0)].iloc[0]
        eligible = result["max_cooling_W"] <= cfg["validation"]["cooling_W"] and result["min_Q_W"] >= -cfg["validation"]["cooling_W"]
        eligible = bool(eligible and (dose is None or (
            result["min_active_Q_W"] >= -cfg['validation']['cooling_W']
            and result['mean_active_Q_W'] > 1.)))
        print(f"{env['id']} {label}: heating-only={eligible}", flush=True)
        yield dict(env=env["id"], day_of_year=env["day_of_year"], t0_hour=env["t0_hour"], scenario=label,
                   outdoor_C=t0.outdoor_K - 273.15, ghi_W_m2=t0.ghi_W_m2, occupancy_people=t0.occupancy_people,
                   eligible=eligible, **{k: result.get(k) for k in ("max_cooling_W", "min_Q_W", "min_active_Q_W")})
        if not eligible:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--environment")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.environment:
        env = next(e for e in cfg["environments"] if e["id"] == args.environment)
        pd.DataFrame(screen_one(cfg, env, args.out)).to_csv(args.out / f"{args.environment}.csv", index=False)
        return

    def launch(env):
        subprocess.run([sys.executable, "-B", "-m", "src.stage1.screen", "--config", str(args.config),
                        "--out", str(args.out), "--environment", env["id"]], check=True)
        return pd.read_csv(args.out / f"{env['id']}.csv")

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        parts = list(executor.map(launch, cfg["environments"]))
    pd.concat(parts, ignore_index=True).to_csv(args.out / "screening.csv", index=False)
    for env in cfg["environments"]:
        (args.out / f"{env['id']}.csv").unlink()


if __name__ == "__main__":
    main()
