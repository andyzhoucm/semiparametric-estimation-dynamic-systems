#!/usr/bin/env python3
"""Prepare a fresh external HVAC workspace; never simulate or fit a model."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

SEEDS = (20261130, 20261201, 20261203, 20261204, 20261205)
EXPECTED_FMU_SHA256 = "158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a"
PARAMETER_ORDER = ["beta_Q", *[f"theta_{j}" for j in range(1, 7)]]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare(output: Path, fmu: Path, device: str, seeds: tuple[int, ...]) -> None:
    code = Path(__file__).resolve().parent
    experiment = code.parent
    output = output.expanduser().resolve()
    fmu = fmu.expanduser().resolve(strict=True)
    if not fmu.is_file():
        raise ValueError("--fmu must name the downloaded BESTEST Air wrapped.fmu")
    digest = sha256(fmu.read_bytes()).hexdigest()
    if digest != EXPECTED_FMU_SHA256:
        raise ValueError(f"FMU SHA-256 mismatch: {digest}")
    if output.exists():
        raise FileExistsError("--output must be a new workspace; existing runs are never overwritten")
    if output == experiment or experiment in output.parents:
        raise ValueError("Choose --output outside the repository experiment directory")

    # Validate all recipes before creating a partial workspace.
    recipes = {}
    for seed in seeds:
        folder = experiment / "configs" / f"seed{seed}"
        values = {name: read_json(folder / f"{name}.json") for name in ("data", "g", "dml", "stage1", "reference")}
        stage1, data, reference = values["stage1"], values["data"], values["reference"]
        if data["step_s"] != 5 or data["fit_interval_s"] != 5:
            raise ValueError(f"{seed}: Stage 2 must use 5-second observations and response intervals")
        if stage1["primary_step_s"] != 5 or stage1["fit_interval_s"] != 5:
            raise ValueError(f"{seed}: Stage 1 must use 5-second observations and response intervals")
        if reference["parameter_order"] != PARAMETER_ORDER or reference["response_interval_s"] != 5:
            raise ValueError(f"{seed}: compact reference does not match the 5-second seven-parameter design")
        if reference["primary_step_s"] != 5 or reference["model"] != "instantaneous_plus_six_lags":
            raise ValueError(f"{seed}: unexpected Stage 1 reference definition")
        recipes[seed] = values

    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(code, output / "code", ignore=shutil.ignore_patterns("runs", "__pycache__", "*.pyc"))
    shutil.copytree(experiment / "experiment", output / "experiment", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    provenance = {
        "purpose": "Fresh workspace prepared from compact configs; no simulator or training was started",
        "seeds": list(seeds), "device": device,
        "fmu": str(fmu), "fmu_sha256": digest,
        "stage1": "Reuse copied calibration candidates by default. Recollect only with a fresh run ID.",
        "reference_qualification": "Calibration/pseudo-true candidates, not verified physical truth; never use for training or checkpoint selection.",
        "files": {},
    }
    for seed, values in recipes.items():
        folder = output / "code" / "configs" / f"seed{seed}"
        for name in ("data", "g", "dml", "stage1"):
            value = dict(values[name])
            if "fmu" in value:
                value["fmu"] = str(fmu)
            if "device" in value:
                value["device"] = device
            write_json(folder / f"{name}.json", value)
        # Preserve the original candidate status rather than upgrading it to truth/frozen.
        write_json(folder / "reference.json", values["reference"])
        reference_path = output / "references" / f"seed{seed}.json"
        write_json(reference_path, values["reference"])
        provenance["files"][str(seed)] = {
            name: sha256((experiment / "configs" / f"seed{seed}" / f"{name}.json").read_bytes()).hexdigest()
            for name in values
        }
    write_json(output / "references" / "README.json", {
        "reference_kind": "Stage 1 model/intervention-design calibration candidate",
        "physical_truth": False,
        "use": "Final post-fit evaluation only; excluded from training, epoch selection, and score-round selection",
        "status": "Preserved independently in each seed JSON",
    })
    write_json(output / "workspace_manifest.json", provenance)
    print(f"Prepared {output}")
    print(f"Seeds: {', '.join(map(str, seeds))}; neural device: {device}")
    print("No simulation, data collection, or training was started.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fmu", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    prepare(args.output, args.fmu, args.device, tuple(args.seeds))


if __name__ == "__main__":
    main()
