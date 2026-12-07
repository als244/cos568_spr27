#!/usr/bin/env bash
# COS568 Assignment 2 — Optional Track 1: Live Step-Speed Leaderboard (ungraded)
# (~1-1.5 min total wall-clock on 4x L40: startup/compile + 1 warmup + 3 timed steps)
#
# Staff Invocation Contract:
#   bash a2/challenge_speed.sh <out_csv_path>
#   - Executed from the root of your submitted repo on a clean 4x L40 node with
#     setup/env.sh sourced ($OLMOE_WEIGHTS, $COS568_DATA_DIR, $COS568_ROOT,
#     $CHALLENGE_ENV_DIR, $CHALLENGE_PKGS set; compute nodes have no internet).
#   - Hard timeout: 5 minutes.
#   - Must exit 0 and write a CSV at "$1" containing columns:
#       tok_per_s, tok_per_s_per_gpu, tflops_per_gpu, mfu, peak_gib, step_s
#
# Custom Python packages (optional):
#   Pre-install extra packages on the login node into either:
#     $COS568_HOME/challenge_pkgs  (via `uv pip install --target "$COS568_HOME/challenge_pkgs" <pkg>`)
#   or a full standalone venv at:
#     $COS568_HOME/envs/challenge  (via `uv venv "$COS568_HOME/envs/challenge"` + `uv pip install ...`)
#   Both paths are readable by staff and auto-activated below!
#
# Rules:
#   - Full 16-layer OLMoE-1B-7B on real coding_agent_v1 data (global_batch_tokens=131072,
#     counting real non-padded tokens only).
#   - Must use full-parameter AdamW (same optimizer math/work across all Track 1 entries;
#     no SGD, Adafactor, Muon, LoRA, or parameter freezing).
#   - 1 warmup step + 3 timed steps, reporting the median of the 3 timed steps.
#   - Fair game: custom Triton/CUDA kernels, comm/compute overlap, FSDP2, DeepSpeed, etc.
#   - Keep extra files under a2/challenge/ (packaged by `make submit-speed`).
set -euo pipefail

if [ -f "${CHALLENGE_ENV_DIR:-}/bin/activate" ]; then
  source "$CHALLENGE_ENV_DIR/bin/activate"
fi
if [ -d "${CHALLENGE_PKGS:-}" ]; then
  export PYTHONPATH="$CHALLENGE_PKGS:${PYTHONPATH:-}"
fi

OUT_CSV="${1:-results/a2/speed_bench.csv}"
CSV_NAME="$(basename "$OUT_CSV")"

torchrun --standalone --nproc_per_node=4 a2/bench_scaling.py \
  --mode dp_zero1 \
  --microbatch-tokens 8192 \
  --global-batch-tokens 131072 \
  --warmup 1 \
  --iters 3 \
  --csv "$CSV_NAME"

if [ "results/a2/$CSV_NAME" != "$OUT_CSV" ]; then
  cp "results/a2/$CSV_NAME" "$OUT_CSV"
fi
