#!/usr/bin/env bash
# Runs Figures 1, 6, 7, 10, 13 and 14 on one A100 (minutes, not hours).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
unset PYTHONPATH
export MAMBA_ROOT_PREFIX=/content/mm MPLBACKEND=Agg
RUN="/content/micromamba run -n pod"
cd /content/vattention/pod_attn
mkdir -p output/fig1 output/fig10 graphs
python3 "$HERE/scripts/prepare_no_flashinfer.py" .

# Figure 7: halve the arrays so that the benchmark fits in 40 GB (skipped if already applied)
grep -q '1L << 33L' tests/micro_compute_mem.cu || patch -p1 < "$HERE/patches/micro_compute_mem_40gb.patch"
$RUN make run_figure7
$RUN python scripts/extract_fig7.py output/fig7.txt > output/fig7_parsed.txt
$RUN python "$HERE/scripts/plot_fig7_40gb.py" output/fig7_parsed.txt graphs/fig7.png

$RUN make figure13 figure14

$RUN python tests/fig6_nofi.py > output/fig6.txt
$RUN make gen_figure6

# Hardware counters (NVIDIA ncu). The runtime panel of Figure 1 needs FlashInfer and is skipped.
$RUN bash tests/fig10_nosudo.sh
$RUN make gen_figure10
$RUN bash tests/fig1_nofi.sh fa
$RUN bash tests/fig1_nofi.sh pod
$RUN python scripts/extract_fig1.py output/fig1/
