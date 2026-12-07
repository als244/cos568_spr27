#!/usr/bin/env bash
# COS568 Assignment 2 — Optional Track 2: 20-Minute Coding-Agent Challenge (ungraded)
#
# Staff Invocation Contract (run offline after the A2 deadline on a clean 4x L40 node):
#   bash a2/challenge.sh <out_ckpt_dir>
#   - Executed from the root of your `make handin A=2` repo with setup/env.sh sourced
#     ($OLMOE_WEIGHTS, $COS568_DATA_DIR, $COS568_ROOT, $CHALLENGE_ENV_DIR,
#     $CHALLENGE_PKGS set; compute nodes have no internet).
#   - Hard wall-clock cap: 20 minutes (staff enforces a 21-min kill timeout).
#   - Must exit 0 and export a valid HuggingFace OLMoE checkpoint to "$1" containing
#     config.json, model safetensors, and tokenizer files loadable by
#     transformers.AutoModelForCausalLM.from_pretrained("$1").
#   - Optional: write results/a2/finetune_summary.json so throughput & tokens also display.
#
# Pre-Deadline Admission Check (`make check-challenge`):
#   Staff runs `CHALLENGE_SMOKE=1 bash a2/challenge.sh <tmp_ckpt_dir>` with a 3-min
#   timeout and verifies the exported checkpoint loads and generates via transformers.
#   When CHALLENGE_SMOKE=1, run 1-2 training steps using your real code/packages and
#   export a valid checkpoint to "$1".
#
# Custom Python packages (optional):
#   Pre-install extra packages on the login node into either:
#     $COS568_HOME/challenge_pkgs  (via `uv pip install --target "$COS568_HOME/challenge_pkgs" <pkg>`)
#   or a full standalone venv at:
#     $COS568_HOME/envs/challenge  (via `uv venv "$COS568_HOME/envs/challenge"` + `uv pip install ...`)
#   Both paths are readable by staff and auto-activated below!
#
# Rules:
#   - Must initialize from $OLMOE_WEIGHTS (OLMoE-1B-7B-0924 Base).
#   - Must train only on $COS568_DATA_DIR (coding_agent_v1).
#   - Everything else is fair game: ANY optimizer (AdamW, Muon, Adafactor, Shampoo,
#     custom optimizers, LoRA or full SFT), custom hyperparameters/schedules, custom
#     data-bucket sampling/curriculum, custom Triton/CUDA kernels, comm/compute overlap,
#     PyTorch FSDP2, DeepSpeed, etc.
#   - Keep extra files under a2/challenge/ (packaged by `make handin A=2`).
set -euo pipefail

if [ -f "${CHALLENGE_ENV_DIR:-}/bin/activate" ]; then
  source "$CHALLENGE_ENV_DIR/bin/activate"
fi
if [ -d "${CHALLENGE_PKGS:-}" ]; then
  export PYTHONPATH="$CHALLENGE_PKGS:${PYTHONPATH:-}"
fi

OUT_DIR="${1:?Usage: bash a2/challenge.sh <out_dir>}"

if [ "${CHALLENGE_SMOKE:-0}" = "1" ]; then
  torchrun --standalone --nproc_per_node=4 a2/finetune.py \
    --max-steps 2 \
    --skip-val \
    --no-compile \
    --microbatch-tokens 8192 \
    --global-batch-tokens 131072 \
    --lr 1e-4 \
    --out-dir "$OUT_DIR"
else
  torchrun --standalone --nproc_per_node=4 a2/finetune.py \
    --time-limit-min 20 \
    --microbatch-tokens 8192 \
    --global-batch-tokens 131072 \
    --lr 1e-4 \
    --out-dir "$OUT_DIR"
fi
