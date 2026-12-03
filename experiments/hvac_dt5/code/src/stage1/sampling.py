"""Check sensitivity of the seven-parameter fit to decimating the same FMU trajectory."""
import argparse
from pathlib import Path

import pandas as pd

from src.stage1.analyze import DX, build_dataset
from src.stage1.collect import ROOT, load_config
from src.stage1.full_analysis import PARAMETERS, errors, fit_frame


def compare(run, environments):
    cfg = load_config(run / "config.yaml")
    rows = []
    interval = cfg["fit_interval_s"]
    native = cfg["primary_step_s"]
    for label in environments:
        raw = run / "raw" / f"{native}s" / label
        for step in (5, 10, 30):
            data, _, _, _ = build_dataset(raw, step, interval)
            keep = data.relative_s.ge(cfg["fit_start_min"] * 60) & data.relative_s.lt(cfg["fit_end_min"] * 60)
            merged = data.loc[keep].groupby(["cell", "relative_s"], as_index=False)[[*DX, "dY_K", "dQ_mean_W"]].mean()
            merged["dQ_J"] = merged.dQ_mean_W * interval
            theta = fit_frame(merged, cfg["confidence_level"])["theta"]
            rows.append({"env": label, "native_step_s": native, "resampled_step_s": step} |
                        dict(zip(PARAMETERS, theta)) | errors(merged, theta))
        print(f"Sampling comparison complete: {label}", flush=True)
    pd.DataFrame(rows).to_csv(run / "results/tables/sampling_sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full7")
    parser.add_argument("--environment", nargs="+", default=["apr13_09", "feb06_09", "dec08_05", "dec08_09"])
    args = parser.parse_args()
    compare(ROOT / "runs" / args.run, args.environment)
