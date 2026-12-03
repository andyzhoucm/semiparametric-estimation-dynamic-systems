"""Collect Stage 1 only. Each design cell is a window and dose in one environment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import pyfmi

from src.features.distributed_lag import WINDOWS_S
from src.simulator.boptest import ENV, command_values, inspect, simulate

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    # JSON syntax is a YAML 1.2 subset and needs no additional parser in the FMU runtime.
    cfg = json.loads(path.read_text())
    if not np.array_equal(np.array(cfg["windows_min"]) * 60, WINDOWS_S):
        raise ValueError("The six research windows are fixed")
    if (cfg["fit_start_min"] + cfg["pre_t0_min"]) * 60 < WINDOWS_S[-1, 1]:
        raise ValueError("Insufficient pre-intervention history")
    warmup_s = cfg["warmup_days"] * 86400
    if warmup_s <= 0 or warmup_s % cfg["warmup_step_s"]:
        raise ValueError("Warmup must be a positive multiple of warmup_step_s")
    for step in cfg["steps_s"]:
        boundaries = np.r_[WINDOWS_S.ravel(), cfg["fit_interval_s"],
                            np.array([cfg[k] for k in ("pre_t0_min", "post_t0_min", "fit_start_min", "fit_end_min")]) * 60]
        if step <= 0 or np.any(boundaries % step):
            raise ValueError(f"Step {step} does not align with design boundaries")
    return cfg


def dump(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def fingerprint(frame):
    return sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()


def max_delta(a, b):
    return float(np.max(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float))))


def collect(cfg_path, run, env_id, step, raw_root=None):
    cfg = load_config(cfg_path)
    env = next(e for e in cfg["environments"] if e["id"] == env_id)
    if step not in cfg["steps_s"]:
        raise ValueError(f"Unexpected step {step}")
    directory = (raw_root if raw_root is not None else ROOT / "runs" / run / "raw") / f"{step}s" / env_id
    directory.mkdir(parents=True, exist_ok=False)
    fmu = (ROOT / cfg["fmu"]).resolve()
    metadata = inspect(fmu)
    dump(directory / "manifest.json", metadata | {"environment": env, "step_s": step, "dataset": "stage1",
         "experiment_id": run, "config": cfg, "python": platform.python_version(), "pyfmi": pyfmi.__version__,
         "numpy": np.__version__, "pandas": pd.__version__})
    start = perf_counter()
    summary = []
    limits = cfg["validation"]
    for j, (a, b) in enumerate(WINDOWS_S.tolist(), start=1):
        pulse = (-b, -a)
        for dose in env.get("doses", cfg["doses"]):
            cell = f"w{j}_{dose['id']}"
            command = command_values(dose, metadata)
            for repeat in range(1, cfg["repeats"] + 1):
                pair_id = f"{cell}_r{repeat}"
                pair = directory / pair_id
                pair.mkdir()
                aa, sa, audit_a = simulate(fmu, env, step, cfg, command, pulse, pair / "A_fmi.log")
                bb, sb, audit_b = simulate(fmu, env, step, cfg, None, None, pair / "B_fmi.log")
                for arm, frame, states in [("A", aa, sa), ("B", bb, sb)]:
                    frame.to_csv(pair / f"{arm}.csv.gz", index=False)
                    relevant = [frame.time_s.iloc[0], audit_a["t0_s"] + pulse[0]]
                    states.loc[states.time_s.isin(relevant)].to_csv(pair / f"{arm}_initial_states.csv", index=False)
                if not aa[["time_s", "side"]].equals(bb[["time_s", "side"]]):
                    raise ValueError(f"Unaligned A/B time grid in {pair_id}")
                before = sa.time_s.le(audit_a["t0_s"] + pulse[0])
                pre_ab = (aa.relative_s < pulse[0]) | ((aa.relative_s == pulse[0]) & aa.side.eq("left"))
                audit = {"pair": pair_id, "cell": cell, "window": j, "dose": dose["id"], "repeat": repeat,
                         "pulse_s": pulse, "command": command, "A": audit_a, "B": audit_b,
                         "max_abs_Z_difference": {k: float(abs(aa[k] - bb[k]).max()) for k in ENV},
                         "max_state_difference_until_pulse": max_delta(sa[before], sb[before]),
                         "max_raw_difference_until_pulse": max_delta(aa.loc[pre_ab].select_dtypes("number"), bb.loc[pre_ab].select_dtypes("number")),
                         "fingerprints": {"A": fingerprint(aa), "B": fingerprint(bb)}}
                dump(pair / "pair.json", audit)
                if (max(audit["max_abs_Z_difference"].values()) > limits["environment_atol"] or
                        audit["max_state_difference_until_pulse"] > limits["state_atol"] or
                        audit["max_raw_difference_until_pulse"] > limits["state_atol"]):
                    raise RuntimeError(f"Failed deterministic pairing in {pair}")
                if (audit_a["max_active_command_error"] > limits["supply_K"]
                        or audit_a["min_active_Q_W"] < -limits['cooling_W']
                        or audit_a['mean_active_Q_W'] <= 1.):
                    raise RuntimeError(f"Failed override or nonheating pulse in {pair}")
                for record in (audit_a, audit_b):
                    if max(record["max_supply_vs_setpoint_K"], record["max_return_vs_room_K"]) > limits["supply_K"] or record["max_port_vs_coil_W"] > limits["enthalpy_W"]:
                        raise RuntimeError(f"Could not validate actual port temperature in {pair}")
                    if record["max_cooling_W"] > limits["cooling_W"] or record["min_Q_W"] < -limits["cooling_W"]:
                        raise RuntimeError(f"Cooling occurred in {pair}")
                if not summary:
                    bb.loc[bb.side.eq("left"), ["time_s", "relative_s", *ENV]].to_csv(directory / "environment.csv.gz", index=False)
                summary.append(audit)
                print(f"{env_id} {step}s {pair_id}: pulse and A/B verified", flush=True)
    repeats_identical = all(len({a["fingerprints"]["A"] for a in summary if a["cell"] == cell}) == 1
                            for cell in {a["cell"] for a in summary})
    baseline_identical = len({a["fingerprints"]["B"] for a in summary}) == 1
    dump(directory / "completed.json", {"pairs": len(summary), "cells": len({a["cell"] for a in summary}),
         "all_B_replays_identical": baseline_identical, "all_A_repeats_identical_within_cell": repeats_identical,
         "elapsed_s": perf_counter() - start,
         "total_FMU_arm_s": sum(a["A"]["elapsed_s"] + a["B"]["elapsed_s"] for a in summary)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/pilot.yaml")
    parser.add_argument("--run", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--raw-root", type=Path)
    args = parser.parse_args()
    collect(args.config, args.run, args.environment, args.step, args.raw_root)


if __name__ == "__main__":
    main()
