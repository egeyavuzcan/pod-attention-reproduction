#!/usr/bin/env bash
# Builds the POD-Attention wheel (about 1.5 hours on 12 CPU cores). A GPU is not used for compiling,
# so this can run on a cheaper runtime. setup.py targets sm_80 (A100) and sm_90 (H100).
set -euo pipefail
unset PYTHONPATH
export MAMBA_ROOT_PREFIX=/content/mm
OUT=${1:-/content/drive/MyDrive/pod}
mkdir -p "$OUT"
cd /content/vattention/pod_attn
rm -rf build dist
/content/micromamba run -n pod bash -c '
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
export LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib
python setup.py bdist_wheel' > "$OUT/build.log" 2>&1
cp dist/*.whl "$OUT/"
/content/mm/envs/pod/bin/python -m pip install --no-deps dist/*.whl
