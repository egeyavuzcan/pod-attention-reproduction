#!/usr/bin/env bash
# Environment for POD-Attention on Google Colab.
# Colab's own Python/PyTorch/CUDA are too new, so everything goes into a separate environment.
set -euo pipefail
cd /content
unset PYTHONPATH
export MAMBA_ROOT_PREFIX=/content/mm
COMMIT=71a0e91aa46ff8fa985bcca3327efe0ab9929a39   # microsoft/vattention version used here
curl -sSL -o micromamba https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
chmod +x micromamba
if [ ! -d vattention ]; then
  git init -q vattention
  git -C vattention remote add origin https://github.com/microsoft/vattention.git
  git -C vattention fetch -q --depth 1 origin "$COMMIT"
  git -C vattention checkout -q FETCH_HEAD
fi
./micromamba create -y -n pod -c conda-forge python=3.12 cuda-toolkit=12.4.0 gxx=12
PIP="/content/mm/envs/pod/bin/python -m pip"
$PIP install --timeout 30 --retries 10 torch==2.4.0
$PIP install "setuptools<70" wheel numpy ninja packaging psutil einops matplotlib seaborn pandas
