#!/usr/bin/env bash
# Group 13 - Nsight Systems: timeline + time per kernel over the training steps only
# Usage: scripts/g13_nsys.sh <label> [extra args for the trainer]
#   scripts/g13_nsys.sh tf32 -f 1
# Profiles the whole run. The kernel table only counts kernels inside the NVTX range
# "train_step" (steps 4-74), so warm-up steps ("warmup_step") and validation are left out.
# The timeline also shows "forward", "backward" and "update" inside each step.
# Output: results/nsys/<label>.nsys-rep (large, not in git; open in nsys-ui) and CSV summaries (in git).
set -euo pipefail
source "$(dirname "$0")/g13_env.sh"
LABEL=${1:?label}; shift
mkdir -p results/nsys
make -s train_gpt2fp32cu
OUT=results/nsys/$LABEL
nsys profile -f true -o "$OUT" -t cuda,nvtx,cublas \
  ./train_gpt2fp32cu -v 100000 -s 100000 -g 2 "$@" > "$OUT.stdout.log" 2>&1
nsys stats --force-export=true -f csv -o "$OUT" --report cuda_gpu_kern_sum --filter-nvtx=train_step "$OUT.nsys-rep"
nsys stats --force-export=true -f csv -o "$OUT" --report nvtx_sum "$OUT.nsys-rep"
echo "Done: $OUT.nsys-rep, ${OUT}_cuda_gpu_kern_sum*.csv (time per kernel), ${OUT}_nvtx_sum.csv (forward/backward/update)"
