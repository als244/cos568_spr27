# COS568: Systems and Machine Learning (Spring 2027) — Assignments

One codebase for the three programming assignments of the course, built around
[OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924) on the `neuronic`
cluster (NVIDIA L40 GPUs).

| # | Topic | GPUs | Handout |
|---|-------|------|---------|
| 1 | GPU measurement and profiling | 1 | [assignments/a1.md](assignments/a1.md) |
| 2 | Training: memory optimization, data & expert parallelism, and coding-agent post-training | 1–4 | [assignments/a2.md](assignments/a2.md) |
| 3 | Inference: High-throughput offline serving for efficient rollouts and evaluation | 1–4 | _coming_ |

## Start here

Read the handout of the current assignment. Everything runs through a handful of commands:

```sh
make check        # verify environment and GPU setup (runs on a GPU node)
make test         # run the public tests and print your score
make test E=6     # run only Exercise 6, with detailed tracebacks
make gpu-shell    # interactive shell on a GPU node (2 hours at most)
make handin       # hand in your work
git pull --no-rebase --no-edit   # pull corrections and later assignments (commit first)
```

Every `make` target loads the shared course environment automatically. Never run GPU work on the login node. For longer jobs, use Slurm batch submission: `sbatch slurm/job.sbatch python ...`.

## Layout

```text
core/               shared systems library across all assignments (model-agnostic)
  data.py           flat-token batches (Batch, Seqs) and SFT packing
  train.py          training step, phase timing, gradient accumulation, chunked CE loss
  prof.py           CUDA timing, NVTX ranges, GPU monitor
  offload.py        CPU-offloaded AdamW optimizer (A2)
  dist.py           DDP and bucketed ZeRO Stage-1 (A2)
  ep.py             Expert Parallelism AllToAll dispatch/combine (A2)
models/olmoe/       OLMoE-1B-7B config, model, recompute/compile/EP, and HF checkpoint I/O
a1/                 Assignment 1 scripts, roofline module, and answers.md
a2/                 Assignment 2 memory/scaling/Nsight/post-training scripts and answers.md
eval/               4-benchmark coding-agent evaluation harness and HTML trace viewer (A2/A3)
assignments/        the assignment handouts
grade/              public tests (do not modify)
setup/env.sh        course environment (loaded automatically by make)
slurm/job.sbatch    batch job wrapper
tools/              make check and make handin helpers
results/, reports/  outputs written by your experiments (not in git)
```

## Flat-Token Convention

Sequences in a micro-batch are concatenated without padding: tokens are `[T]` and activations are `[T, D]`. A `Seqs` descriptor (`core/data.py`) records cumulative sequence boundaries (`cu_seqlens`) for FlashAttention's variable-length kernel.

## The Environment

Everyone uses the same prebuilt, read-only environment (Python 3.12, PyTorch 2.13, `uv.lock`). `setup/env.sh` points your shell at it. If you use an AI coding agent on the cluster, it must follow [`AGENTS.md`](AGENTS.md).
