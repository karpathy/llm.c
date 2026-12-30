#!/usr/bin/env bash
# Group 13 - Nsight Systems: timeline + where the GPU time of a training step goes
# Usage: scripts/g13_nsys.sh <label> [extra args for the trainer]
#   scripts/g13_nsys.sh tf32 -f 1
# Outputs (CSV in git, .nsys-rep/.sqlite not):
#   <label>_kern_sum_1step.csv  time per kernel in ONE training step (the first after warm-up).
#                               nsys 2024.2 can't select several NVTX ranges; steps vary < 0.1%.
#   <label>_phases_gpu.csv      GPU time per NVTX range (train_step, forward, backward, update),
#                               projected onto the GPU: NVTX ranges themselves measure CPU time,
#                               which is wrong for backward/update because kernel launches are async.
set -euo pipefail
source "$(dirname "$0")/g13_env.sh"
LABEL=${1:?label}; shift
mkdir -p results/nsys
make -s train_gpt2fp32cu
OUT=results/nsys/$LABEL
nsys profile -f true -o "$OUT" -t cuda,nvtx,cublas \
  ./train_gpt2fp32cu -v 100000 -s 100000 -g 2 "$@" > "$OUT.stdout.log" 2>&1
nsys stats --force-export=true -f csv -o "$OUT" --report cuda_gpu_kern_sum --filter-nvtx=train_step "$OUT.nsys-rep"
mv "${OUT}_cuda_gpu_kern_sum_nvtx=train_step.csv" "${OUT}_kern_sum_1step.csv"
nsys stats --force-export=true -f csv -o "$OUT" --report nvtx_gpu_proj_sum "$OUT.nsys-rep"
mv "${OUT}_nvtx_gpu_proj_sum.csv" "${OUT}_phases_gpu.csv"
echo "Done: $OUT.nsys-rep, ${OUT}_kern_sum_1step.csv, ${OUT}_phases_gpu.csv"
