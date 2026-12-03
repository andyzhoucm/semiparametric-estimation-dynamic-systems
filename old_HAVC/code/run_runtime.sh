#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLBACKEND=Agg
exec "${HVAC_SIM_PYTHON:-python}" -B "$@"
