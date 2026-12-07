# COS568 Assignment 1: Answers

**Name:**
**NetID:**

> Cite exact numbers from your own runs in `results/a1/` and `reports/a1/`, and say which file each number comes from. Replace every placeholder below before running `make handin`.

---

## Question 1 — Roofline, Sustained Clocks, and L2 Bandwidth

**(a)** *`M = 64` comparison (`results/a1/gemm.csv`, `roofline.png`): `lm_head` vs. expert `gate_proj` achieved TFLOP/s, fraction of roofline, and what limits each.*

_(your answer)_

**(b)** *Sustained GEMM drop and 60-second drift (`results/a1/gemm_sustained.csv`, `regimes.py`): hardware limits and implications for short vs. long benchmarks.*

_(your answer)_

**(c)** *Achieved bandwidth > 864 GB/s (`results/a1/ops.csv`, `ops.png`): which tensor sizes and why.*

_(your answer)_

---

## Question 2 — Forward Pass Breakdown and Nsight Profiling

**(a)** *Fill in GPU ms per pass from `results/a1/fwd_small_ranges.csv`, `fwd_large_ranges.csv`, and `forward_floor_ms`:*

| Component (GPU ms / pass) | `fwd_small` (1 × 512) | `fwd_large` (32 × 512) |
|---|---:|---:|
| attention | | |
| experts | | |
| router | | |
| norms | | |
| `lm_head` | | |
| **whole pass** | | |
| compute floor (`forward_floor_ms`) | | |
| memory floor (`forward_floor_ms`) | | |

**(b)** *Regime for each pass; for `fwd_small`, estimate average time per kernel from GPU ops and explain the gap to the roofline floor.*

_(your answer)_

**(c)** *Why Nsight capture noticeably slows `fwd_small` relative to pre-capture timing while `fwd_large` is barely affected.*

_(your answer)_

**(d)** *`fwd_small_naive` vs. `fwd_small` slowdown, dominant CUDA API call in `fwd_small_naive_cuda_api_sum.csv`, calls/layer, and the exact line in `models/olmoe/model.py`.*

_(your answer)_

---

## Question 3 — Training Step Phases and NVTX Behavior

**(a)** *Backward/forward ratio (`results/a1/stages.csv`), why backward ≈ 2× forward FLOPs, and 4-layer vs. 16-layer head + loss share (`train_ranges.csv`).*

_(your answer)_

**(b)** *Measured optimizer time vs. `optimizer_floor_ms`, optimizer share at 8,192 vs. 512 tokens, and why MoE spends more step time in the optimizer than a dense model.*

_(your answer)_

**(c)** *Why the `backward` NVTX range reports almost no GPU time in `train_ranges.csv`, which CPU thread launches backward kernels in Nsight `CUDA HW`, and what that implies.*

_(your answer)_

---

## Question 4 — Memory Timeline and Naive MoE Backward Blowup

**(a)** *Allocated GPU memory shape in `reports/a1/train.pickle` (`memory_viz`): where peak occurs, static state vs. activations, and dominant peak tensors.*

_(your answer)_

**(b)** *`train_naive` backward slowdown, dominant kernels in `train_naive_cuda_gpu_kern_sum.csv`, expression in `_experts_naive`, and why `_experts_grouped` avoids them.*

_(your answer)_

---

## Question 5 — Expert Routing Skew (Preview for Assignment 2)

*Fill in across-layer averages from `results/a1/routing.csv` (`routing.png`):*

| Weights | Mean `max_over_mean` (busiest expert) | Mean `ep8_max_over_mean` (busiest 8-GPU EP rank) |
|---|---:|---:|
| Pretrained (`OLMoE-1B-7B`) | | |
| Random init | | |

*Describe Layers 0, 7, and 15, why random init is heavily skewed, and how pretrained skew will affect synchronized EP step time in Assignment 2:*

_(your answer)_

---

## Optional Challenges

*What you tried and what you measured before and after (leave blank if none).*

---

## AI Tools

*In a sentence or two: which AI tools did you use, and for what?*
