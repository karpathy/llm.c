#!/usr/bin/env bash
# Group 13 - timing benchmark for train_gpt2_fp32.cu
# Usage: scripts/g13_bench.sh <label> <repeats> [extra args for the trainer]
#   scripts/g13_bench.sh tf32 3 -f 1          # default baseline (TF32 in cuBLAS)
#   scripts/g13_bench.sh fp32 3 -f 0          # pure FP32 accuracy reference
#   scripts/g13_bench.sh lt   3 -f 1 -k 2     # T3 cuBLASLt (once implemented)
#   scripts/g13_bench.sh lt-bf16 3 -k 2 -p 1  # T3 + T4 (once implemented)
# Validation only at the start and end, sampling only at the end (option A), so no
# pauses between timed steps. Your own args come last, so they override these.
# Per run: one row in results/bench.csv, full log in results/logs/ (not in git),
# per-step loss in results/losses/ (in git, for loss curves).
set -euo pipefail
source "$(dirname "$0")/g13_env.sh"
LABEL=${1:?label}; REPS=${2:?repeats}; shift 2
mkdir -p results/logs results/losses
make -s train_gpt2fp32cu
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
git diff --quiet -- . ":!results" 2>/dev/null || COMMIT="$COMMIT+dirty"   # uncommitted changes: commit the code before final measurements
CSV=results/bench.csv
[ -f "$CSV" ] || echo "date,label,run,commit,tf32,impl,precision,steps,warmup,mean_ms,std_ms,tok_per_s,llmc_mem_mib,gpu_mem_mib,first_val_loss,final_val_loss,final_train_loss,args" > "$CSV"
for r in $(seq 1 "$REPS"); do
  STAMP=$(date +%Y%m%d-%H%M%S)
  LOG=results/logs/${LABEL}_run${r}_${STAMP}.log
  LOSS=results/losses/${LABEL}_run${r}_${STAMP}.txt
  { nvidia-smi -L; nvidia-smi --query-gpu=driver_version,clocks.sm,clocks.mem --format=csv; } > "$LOG" 2>&1 || true
  ./train_gpt2fp32cu -v 100000 -s 100000 -o "$LOSS" "$@" >> "$LOG" 2>&1
  LINE=$(grep '^RESULT' "$LOG")
  get() { echo "$LINE" | tr ' ' '\n' | grep "^$1=" | cut -d= -f2; }
  echo "$(date -Iseconds),$LABEL,$r,$COMMIT,$(get tf32),$(get impl),$(get precision),$(get steps),$(get warmup),$(get mean_ms),$(get std_ms),$(get tok_per_s),$(get llmc_mem_mib),$(get gpu_mem_mib),$(get first_val_loss),$(get final_val_loss),$(get final_train_loss),\"$*\"" >> "$CSV"
  echo "[$LABEL run $r/$REPS] $LINE"
done
