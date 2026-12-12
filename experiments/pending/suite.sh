#!/usr/bin/env bash
# From repository root: bash experiments/pending/suite.sh /absolute/external/root [workers]
set -euo pipefail
cd "$(dirname "$0")"
out="${1:?pass absolute output directory outside Git}"
[[ "$out" = /* ]] || { echo "Absolute output path required" >&2; exit 2; }
workers=${2:-4}
mkdir -p "$out"
python check.py
python run.py smoke --out "$out" --workers "$workers" --steps 5 --epochs 2 --reps 1
for group in scalar initial hybrid stepsize horizon; do
    case "$group" in
        scalar) reps=50 ;;
        hybrid|initial) reps=20 ;;
        *) reps=10 ;;
    esac
    python run.py "$group" --out "$out" --workers "$workers" --reps "$reps" --steps 10 --epochs 20 2>&1 | tee -a "$out/$group.log"
done
