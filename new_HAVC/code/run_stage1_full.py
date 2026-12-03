"""Run the instantaneous-heat plus six-lag Stage 1 experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys

from src.stage1.archive import pack
from src.stage1.collect import ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full7")
    parser.add_argument("--config", type=Path, default=ROOT / "config/full.yaml")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Run name must be an identifier")
    run = ROOT / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    config = run / "config.yaml"
    if not config.exists():
        config.write_bytes(args.config.read_bytes())
    elif not args.analyze_only and config.read_bytes() != args.config.read_bytes():
        raise ValueError("A run's configuration is immutable. Choose a new --run ID.")
    cfg = load_config(config)
    if cfg.get("model") != "instantaneous_plus_six_lags":
        raise ValueError("Stage 1 Full needs the agreed seven-parameter model")
    raw_dir = run / "raw"
    log_dir = run / "logs"
    log_dir.mkdir(exist_ok=True)

    def launch(task):
        env, step = task
        label = f"{env['id']}_{step}s"
        directory = raw_dir / f"{step}s" / env["id"]
        if not (directory / "completed.json").is_file():
            with (log_dir / f"{label}.log").open("a") as stream:
                subprocess.run([sys.executable, "-B", "-u", "-m", "src.stage1.collect", "--config", str(config),
                                "--run", args.run, "--environment", env["id"], "--step", str(step),
                                "--raw-root", str(raw_dir)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                               check=True)
        pack(directory)
        print(f"Collected and verified {label}", flush=True)

    if not args.analyze_only:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            list(executor.map(launch, [(env, step) for env in cfg["environments"] for step in cfg["steps_s"]]))
    if not args.collect_only:
        from src.stage1.full_analysis import analyze_full
        analyze_full(run, cfg)


if __name__ == "__main__":
    main()
