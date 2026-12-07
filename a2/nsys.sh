#!/usr/bin/env bash
# Capture an Nsight Systems trace over steady-state compiled training steps (steps 2..3)
# using --capture-range=cudaProfilerApi (excludes warmup and torch.compile overhead),
# and export summary CSVs to results/a2/.
#
#   bash a2/nsys.sh offload  1 --mode offload  --microbatch-tokens 8192 --global-batch-tokens 65536
#   bash a2/nsys.sh dp_zero1 4 --mode dp_zero1 --microbatch-tokens 8192 --global-batch-tokens 65536
#   bash a2/nsys.sh ep4      4 --mode ep --ep-size 4 --microbatch-tokens 8192 --global-batch-tokens 65536
#
# Writes reports/a2/<name>.nsys-rep (open in Nsight Systems GUI -> CUDA HW tab)
# and results/a2/<name>_{cuda_gpu_kern_sum,nvtx_gpu_proj_trace,cuda_api_sum}.csv.
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: bash a2/nsys.sh <name> <nproc> [bench_scaling.py args...]" >&2
  exit 1
fi

name="$1"
nproc="$2"
shift 2

mkdir -p reports/a2 results/a2
if [ "${nproc}" -eq 1 ]; then
  cmd=(python a2/bench_scaling.py --warmup 2 --iters 2 --profile-range "$@")
else
  cmd=(torchrun --standalone --nproc_per_node="${nproc}" a2/bench_scaling.py --warmup 2 --iters 2 --profile-range "$@")
fi

nsys profile \
  --output="reports/a2/${name}" \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --sample=none \
  "${cmd[@]}"

nsys stats \
  --report cuda_gpu_kern_sum,nvtx_gpu_proj_trace,cuda_api_sum \
  --format csv \
  --force-export=true \
  --output="results/a2/${name}" \
  "reports/a2/${name}.nsys-rep" >/dev/null

echo "wrote reports/a2/${name}.nsys-rep and results/a2/${name}_*.csv"
