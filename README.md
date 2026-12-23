# Reproducing POD-Attention on a single A100

A partial reproduction of **POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference** (Kamath et al., ASPLOS 2025, [paper](https://doi.org/10.1145/3676641.3715996)), using the authors' code from [microsoft/vattention](https://github.com/microsoft/vattention/tree/71a0e91aa46ff8fa985bcca3327efe0ab9929a39/pod_attn). Done for CENG526 High Performance AI at IZTECH.

**Main result:** POD-Attention is on average **31% faster** than running the prefill and decode FlashAttention kernels one after the other (paper: 28%), and it was never slower in the 1393 configurations that pass the paper's filter.

![Figure 11, paper and reproduction](figures/compare_fig11.png)

## Results

| Figure | Attention shape | What it measures | Paper (A100 80 GB) | This reproduction (A100 40 GB) |
|---|---|---|---|---|
| 1 | Llama-3-8B, split over 2 GPUs | Compute and memory use | The idle resource is mostly under 10% | The idle resource is under 10% |
| 6 | Yi-6B | Attention time per prefill chunk | POD fastest | POD fastest, 1.30x and 1.43x on average |
| 7 | none (micro-benchmark) | Gain of CTA / streams / intra-thread fusion | 3% / 7% / 13% | 4% / 7% / 13% |
| 10 | Llama-2-7B | Decode compute use, tile size 128 to 16 | about 70% to 10% | 70% to 9% |
| **11** | Llama-3-8B and Yi-6B, 7 setups | **Speedup over serial, main sweep** | **mean 28%, max 59%** | **mean 31%, max 78%** |
| 13 | Llama-3-8B | 2 or 4 CTAs per SM | 2 is better at long context | Same |
| 14 | Llama-3-8B and Yi-6B | Proportional vs. 50:50 SM split | up to 14% less time | up to 16% less time |

`python scripts/summarize_results.py` prints the numbers for Figures 6, 7, 11, 13 and 14 from the raw files in `results/`. The values for Figures 1 and 10 are in `results/fig1/` and `results/fig10/`. Side-by-side plots are in `figures/compare_fig*.png`.

### Worth knowing

- **The filter matters.** Figure 11 keeps only cases where prefill and decode each take at least 20% of the serial time, as the paper states in Section 5.1. Over all 4410 configurations the mean gain is 16%, and POD is slower than serial in 210 of them (4.8%), by at most 6%.
- **The maximum is higher than in the paper** (78% vs. 59%). The cause was not measured. The GPU model and software setup differ.
- **HFuse** is slower than serial in 47 of the 1393 filtered configurations, and up to 2.5% faster than POD in the early chunks of Figure 6 at batch size 54.
- **Correct output:** the scripts for Figures 6, 11, 13 and 14 compare POD's output with FlashAttention's (tolerance 1e-3). No mismatch occurred.

## What was measured

These are benchmarks of the attention kernels. The authors' scripts use the attention shape of each model (number of heads, head size) with random tensors. No model weights are loaded and no text is generated.

## Not reproduced

| Experiment | Reason |
|---|---|
| Figure 12 and the end-to-end latency table (`make figure12`, `make table6`) | They need two GPUs; the authors estimate 9 and 4 hours |
| FlashInfer baselines in Figure 11, and the runtime panel of Figure 1 | FlashInfer was not installed |

## Differences from the authors' setup

- Google Colab with an A100-SXM4-40GB, and micromamba in place of Docker or conda. CUDA 12.4, Python 3.12, PyTorch 2.4.0, built from source.
- Figure 7 needs 64 GB of GPU memory as written. Its arrays are halved to fit in 40 GB (`patches/`), so absolute times are about half; relative gains are compared.
- Copies of the test scripts for Figures 1, 6 and 11 run without FlashInfer. `sudo` is removed from the profiler scripts, because Colab runs as root.
- Figures 1, 7 and 11 are drawn with the plotting scripts in `scripts/`.

## Running it

In a Colab terminal, with this repository at `/content/pod-attention-reproduction` and Google Drive mounted:

```sh
cd /content/pod-attention-reproduction
bash scripts/01_setup.sh       # separate environment, authors' code
bash scripts/02_build.sh       # compiles POD-Attention; 1.5 hours or more, no GPU used
bash scripts/03_run_short.sh   # Figures 1, 6, 7, 10, 13, 14; needs an A100
bash scripts/04_run_fig11.sh   # Figure 11; authors estimate 2 hours
```

`02_build.sh` saves the compiled wheel to Google Drive, so the build can run on a cheaper machine. On a new machine, run `01_setup.sh` and install that wheel instead of building again:

```sh
/content/mm/envs/pod/bin/python -m pip install --no-deps /content/drive/MyDrive/pod/*.whl
```

Outputs go to `/content/vattention/pod_attn/output` and `graphs`. An A100 is required: the Figure 7 code assumes its 108 SMs.

The run scripts collect the commands used in the original interactive session. They have not been run again from start to finish in this form.

## Contents

- `scripts/`: setup, build, run, plotting and summary
- `patches/`: the change for Figure 7
- `results/`: measured data
- `figures/`: plots, and comparisons with the paper

## Credits

POD-Attention and the benchmark code are by the paper's authors, under the MIT license (`LICENSE-vattention`). `scripts/plot_fig7_40gb.py` and the patch are based on their files. The panels labelled "Paper" in the comparison figures are taken from Kamath et al., ASPLOS 2025.
