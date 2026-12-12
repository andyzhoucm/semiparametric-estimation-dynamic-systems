"""Verify the selected runtime. This does not start a simulation or train a model."""
import argparse
import ctypes
import hashlib
import importlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU = ["numpy", "scipy", "pandas", "matplotlib", "sklearn"]
MODES = {
    "cpu": CPU,
    "ode": CPU + ["torch"],
    "scalar": CPU + ["torch", "numba"],
    "full": CPU + ["torch", "numba", "xgboost"],
    "fmu": CPU[:-1] + ["pyfmi"],
}


def check_fmu(path):
    sys.path.insert(0, str(ROOT / "experiments/hvac_dt5/code"))
    from prepare_suite import EXPECTED_FMU_SHA256
    from pyfmi import load_fmu

    path = path.expanduser().resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_FMU_SHA256:
        raise SystemExit(f"Unexpected FMU SHA-256: {path}")
    try:
        ctypes.CDLL("libgfortran.so.4")
    except OSError as error:
        print(f"Legacy runtime probe: {error}. Trying the FMU loader directly.")
    with tempfile.TemporaryDirectory() as tmp:
        model = load_fmu(str(path), log_file_name=str(Path(tmp) / "check.log"), log_level=3)
        model.free_instance()
    print("Verified FMU checksum and native loading:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--fmu", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.mode == "fmu" and not args.fmu:
        parser.error("pass --fmu /absolute/path/to/wrapped.fmu")
    print("Python", sys.version.split()[0], sys.executable, flush=True)
    failed = []
    for name in MODES[args.mode]:
        try:
            module = importlib.import_module(name)
            print(name, getattr(module, "__version__", "import OK"))
        except Exception as error:
            failed.append(f"{name}: {error}")
    if failed:
        raise SystemExit("\n".join(failed))
    if "torch" in MODES[args.mode]:
        import torch

        print("Torch CUDA build:", torch.version.cuda, "GPU available:", torch.cuda.is_available())
        if args.cuda or args.mode == "scalar":
            if not torch.cuda.is_available():
                raise SystemExit("Need CUDA-enabled PyTorch and a visible NVIDIA GPU.")
            torch.ones(1, device="cuda")
            print(torch.cuda.get_device_name())
    elif args.cuda:
        parser.error("--cuda requires ode, scalar or full")
    if args.mode == "fmu":
        check_fmu(args.fmu)


if __name__ == "__main__":
    main()
