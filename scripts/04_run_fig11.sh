#!/usr/bin/env bash
# Runs the main sweep, Figure 11: 4410 configurations (the authors estimate 2 hours).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
unset PYTHONPATH
export MAMBA_ROOT_PREFIX=/content/mm
cd /content/vattention/pod_attn
mkdir -p output
python3 "$HERE/scripts/prepare_no_flashinfer.py" .
/content/micromamba run -n pod python -u tests/fig11_nofi.py > output/fig11_nofi.txt
