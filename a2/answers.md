# COS568 Assignment 2: Answers

**Name:**
**NetID:**

Leaderboard Handle (optional, for the Optional Leaderboard Challenges — public nickname, blank for anonymous ID, or `opt-out`):

> Cite exact numbers from your own runs in `results/a2/` and `reports/a2/` (naming the file for each number), and cite exact `task_id`s from `trace_viewer_ref.html` in Question 5. Replace every placeholder below before running `make handin A=2`.

---

## Question 1 — Single-GPU: Sequence Packing & Memory Techniques

**(a)** *Packed vs. naive padded utilization (`results/a2/packing.csv`), compute wasted by fixed-length padding, and why flat `Seqs` + `varlen_attn` prevent cross-conversation leakage.*

_(your answer)_

**(b)** *Micro-batch sizing, measured activation-recomputation overhead `(T_ckpt − T_no_ckpt) / T_ckpt` & crossover, `torch.compile(dynamic=True)` speedup & VRAM savings (`results/a2/recompute.csv`), and selective AC / compiler min-cut options (`CheckpointPolicy`, `activation_memory_budget`, partial layer checkpointing).*

_(your answer)_

**(c)** *Why full 16-layer OLMoE OOMs on one 44.4 GiB L40, VRAM saved by `CpuOffloadAdamW`, and how larger `global_batch_tokens` amortizes offload cost (`results/a2/offload.csv`).*

_(your answer)_

---

## Question 2 — Standard DDP vs. ZeRO Stage-1 Scaling

**(a)** *4-layer Standard DDP vs. ZeRO-1 head-to-head (`results/a2/ddp_vs_zero1.csv`):*

| 4-Layer 2-GPU Mode (`mb=8192`, `gtok=65536`) | Step (s) | tok/s | Peak VRAM (GiB) |
|---|---:|---:|---:|
| Standard DDP (`all_reduce`) | | | |
| ZeRO-1 (`reduce_scatter` + `all_gather`) | | | |

*Explain why both perform identical math and communication volume (`2(W-1)/W * Psi`) yet only ZeRO-1 fits full 16-layer OLMoE on GPU:*

_(your answer)_

**(b)** *Full 16-layer scaling (`results/a2/scaling.csv`, `scaling.png`):*

| Configuration (16L, `mb=8192`, `gtok=131072`) | GPUs | Aggregate tok/s | tok/s / GPU | TF/s / GPU | MFU (%) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| CPU Offload | 1 | | | | | |
| DDP + CPU Offload | 2 | | | | | |
| DP + ZeRO-1 | 2 | | | | | |
| DP + ZeRO-1 | 4 | | | | | |

*Explain why DP + ZeRO-1 beats DDP + CPU Offload and what limits scaling efficiency from 2 to 4 GPUs:*

_(your answer)_

---

## Question 3 — Expert Parallelism, Load Imbalance, and Nsight `CUDA HW` Diagnosis

**(a)** *Single-MoE forward head-to-head (`results/a2/moe_dp_vs_ep.csv`, `moe_dp_vs_ep.png`) and full 16-layer 4-GPU parallelism comparison (`results/a2/scaling.csv`):*

| 4-GPU Configuration (16L, `mb=8192`, `gtok=131072`) | Aggregate tok/s | tok/s / GPU | TF/s / GPU | MFU (%) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|---:|
| DP=4 + ZeRO-1 | | | | | |
| Pure EP=4 | | | | | |
| Hybrid DP2×EP2 | | | | | |

*Explain why EP=4 beats DP=4 at small T (64–256), where they cross, why DP=4 wins at large T, and how that explains the full 16-layer table above:*

_(your answer)_

**(b)** *EP=4 routing load imbalance (`results/a2/ep_imbalance.csv`, `reports/a2/ep4.nsys-rep`):*

| EP=4 Routing (`mb=8192`, `gtok=65536`) | Mean `ep_max_over_mean` | Worst Layer | Step (s) | tok/s | Slowdown vs. Uniform |
|---|---:|---:|---:|---:|---:|
| Uniform (balanced) | 1.00× | 1.00× | | | 1.00× |
| Pretrained (`coding_agent_v1`) | | | | | |
| Random init | | | | | |

*Describe how straggler ranks appear across all 4 GPUs in `ep4.nsys-rep` (`CUDA HW`) and compare to your A1 Question 5 prediction:*

_(your answer)_

**(c)** *Nsight `CUDA HW` 3-way step breakdown — essential compute vs. redundant recomputation vs. exposed stalls (`reports/a2/offload.nsys-rep`, `dp_zero1.nsys-rep`, `ep4.nsys-rep`):*

| Trace (`16L`, `mb=8192`, `gtok=65536`) | Est. Essential Compute (%) | Est. Recompute (%) | Est. Exposed Stall / Comm (%) | Primary Bottleneck |
|---|---:|---:|---:|---|
| `offload.nsys-rep` (1 GPU) | | | | |
| `dp_zero1.nsys-rep` (4 GPUs) | | | | |
| `ep4.nsys-rep` (4 GPUs) | | | | |

*Explain how a production trainer hides or eliminates each stall, how selective/partial AC trades `dp_zero1`'s unused VRAM headroom back for throughput, and when EP beats DP + ZeRO-1 (NVLink vs. PCIe, expert count, `global_batch_tokens`):*

_(your answer)_

---

## Question 4 — Coding-Agent Post-Training Dynamics and Sanity Eval

**(a)** *Training time, tokens, average throughput, and Step-0 vs. Final 4-bucket validation losses (`results/a2/finetune_summary.json`, `finetune_log.jsonl`):*

| Validation Bucket | Step-0 Loss | Final Loss | Δ Loss |
|---|---:|---:|---:|
| `general_instruct` | | | |
| `python_coding` | | | |
| `tool_calling` | | | |
| `coding_agent` | | | |
| **Mean** | | | |

*Report wall-clock time, tokens, throughput (tok/s, TF/s/gpu, MFU%), and explain which buckets improved most vs. barely moved:*

_(your answer)_

**(b)** *Tool Calling sanity eval (`results/a2/eval_sft.json`) vs. Base, Instruct, and Staff references:*

| Benchmark | Step-0 Base | Step-0 Instruct | Your 10M SFT (`eval_sft.json`) | Staff 10M Ref | Staff 50M Ref |
|---|---:|---:|---:|---:|---:|
| Tool Calling (JSON / Name / Exact) | 0.0 / 0.0 / 0.0% | 49.0 / 34.0 / 16.0% | | 97.5 / 69.5 / 55.5% | 99.0 / 70.0 / 58.0% |
| HumanEval (pass@1) | 0.0% | 40.2% | — | 16.5% | 23.8% |
| MBPP-Sanitized (pass@1) | 0.4% | 35.0% | — | 30.0% | 40.1% |
| MiniDebug-60 (Pass / Avg Turns) | 0.0% / 5.92 | 0.0% / 1.25 | — | 38.3% / — | 68.3% / 5.32 |

*Explain why OLMoE-1B-7B-Instruct lags on Tool Calling and MiniDebug-60 while leading on HumanEval:*

_(your answer)_

---

## Question 5 — Qualitative Trace Investigation & Eval Critique (`trace_viewer_ref.html`)

**(a)** *Passing multi-file MiniDebug-60 task (cite exact `task_id`): tool sequence, bug localization, and why Base/Instruct failed.*

_(your answer)_

**(b)** *Failing MiniDebug-60 task (cite exact `task_id`): concrete failure pattern.*

_(your answer)_

**(c)** *Failing HumanEval or Tool Calling task (cite exact `task_id`) where Instruct beats SFT (or both fail) + one concrete systems, data-mix, optimizer, or hyperparameter improvement.*

_(your answer)_

**(d)** *Benchmark & evaluation critique (cite exact `task_id`): one task where the post-trained model's output is reasonable/correct yet marked wrong, why the grader penalized it, and how to fix the prompt or rubric.*

_(your answer)_

---

## Optional Leaderboard Challenges

*What you tried in Track 1 or Track 2, and what you measured before and after (leave blank if none).*

---

## AI Tools

*In a sentence or two: which AI tools did you use, and for what?*
