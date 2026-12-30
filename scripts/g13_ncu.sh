#!/usr/bin/env bash
# Group 13 - Nsight Compute: detailed metrics of one kernel inside the training steps
# Usage: scripts/g13_ncu.sh <label> <kernel-name-regex> [launch] [extra args for the trainer]
#   scripts/g13_ncu.sh softmax softmax_forward_kernel5 -f 1          # first 3 launches after warm-up
#   scripts/g13_ncu.sh k4-fc  matmul_forward_kernel4 2 -f 1          # only launch 2 = layer 0 MLP up
#   scripts/g13_ncu.sh k4-lm  matmul_forward_kernel4 48 -f 1         # only launch 48 = logits matmul
# Launch = position among the matching kernel's launches in training steps, counted from 0.
# Forward matmul order per step: L0 qkv(0) attproj(1) fc(2) fcproj(3), L1 qkv(4) ... logits(48).
# Check the matrix size in the output the first time you use a launch number.
# --clock-control none is required on our MIG slice: ncu cannot lock the clocks there,
# so take times from g13_bench.sh, and only hardware metrics (throughput, FLOP/s, bytes) from ncu.
# Output: results/ncu/<label>.ncu-rep (large, not in git; open in ncu-ui) and <label>.csv (in git).
set -euo pipefail
source "$(dirname "$0")/g13_env.sh"
LABEL=${1:?label}; KERNEL=${2:?kernel regex}; shift 2
SELECT=(-c 3)
if [[ $# -gt 0 && $1 =~ ^[0-9]+$ ]]; then SELECT=(--launch-skip "$1" -c 1); shift; fi
mkdir -p results/ncu
make -s train_gpt2fp32cu
ncu -f -o "results/ncu/$LABEL" --clock-control none --set full \
  --nvtx --nvtx-include "train_step/" \
  -k "regex:$KERNEL" "${SELECT[@]}" \
  ./train_gpt2fp32cu -v 100000 -s 100000 -g 2 "$@" > "results/ncu/$LABEL.stdout.log" 2>&1
ncu -i "results/ncu/$LABEL.ncu-rep" --page details --csv > "results/ncu/$LABEL.csv"
echo "Done: results/ncu/$LABEL.ncu-rep and results/ncu/$LABEL.csv"
