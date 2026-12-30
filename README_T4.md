# T4: BF16 mixed precision matmuls (`train_gpt2_fp32.cu`)

This part makes the linear layer matrix multiplications of the FP32 trainer run on the Tensor Cores in BF16.
It is mixed precision training, not quantization:

- the operands of the linear layer GEMMs are converted to BF16 just before the GEMM;
- the GEMMs accumulate in FP32 (`CUBLAS_COMPUTE_32F`) and write FP32 outputs;
- the master weights, the activations, the gradients and the optimizer state stay in FP32;
- layernorm, softmax, GELU, the loss and AdamW are unchanged (FP32).

The build, the options and the measurement method of the group are in `G13_NOTES.md`.

## What changed

| File | Change |
|---|---|
| `train_gpt2_fp32.cu` | `convert_bf16_kernel` (FP32 to BF16, float4 loads); `add_bias_kernel`; `matmul_forward_bf16` and the BF16 branch of `matmul_backward` with `cublasGemmEx` (BF16 x BF16 -> FP32); two reused BF16 scratch buffers, counted in `llmc_mem_mib` |
| `test_gpt2_fp32.cu` | error report per tensor; BF16 tolerances in units of the BF16 roundoff; the gradient check now counts for `overall okay` |
| `dev/cuda/convert_bf16.cu` | standalone test and benchmark of the conversion kernel (bit exact against a CPU reference) |
| `scripts/t4_plots.py` | figures and summary tables from the group results in `results/` |

## Options

BF16 is selected with `-k 1 -p 1` (see `G13_NOTES.md` for `-f`, `-k` and `-p`):

| Options | Forward linear GEMMs | Backward linear GEMMs | Attention GEMMs |
|---|---|---|---|
| `-f 0` | `matmul_forward_kernel4` (CUDA cores) | cuBLAS FP32 | cuBLAS FP32 |
| `-f 1` (default) | `matmul_forward_kernel4` (CUDA cores) | cuBLAS TF32 | cuBLAS TF32 |
| `-k 1 -p 1` | cuBLAS BF16 + bias kernel | cuBLAS BF16 | cuBLAS TF32 |

`-p 1` with `-k 0` or `-k 2` stops with an error: `kernel4` has no BF16 version, and the cuBLASLt BF16 version
(bias in the GEMM epilogue) is not done.

The attention GEMMs (`Q K^T` and `att V`) stay in TF32 on purpose: the T x T attention matrix
is ~200 MB per layer, so converting it to BF16 costs more (0.78 ms) than the TF32 GEMM that reads it (~0.6 ms).

## Test

```bash
source scripts/g13_env.sh
make test_gpt2fp32cu
./test_gpt2fp32cu             # fp32 path, absolute tolerance 1e-2 per element (as upstream)
./test_gpt2fp32cu -k 1 -p 1   # bf16 path
```

Both must end with `overall okay: 1`.

With `-p 1` every check compares the relative error of the whole tensor, `sum|calc - ref| / sum|ref|`,
with a limit `k * u`, where `u = 2^-8` is the BF16 unit roundoff. A per element tolerance does not work
for GEMM outputs: the error of a dot product scales with `sum |a_i b_i|`, not with `|sum a_i b_i|`,
so outputs that are small because of cancellation have huge relative errors even when they are correct.

| Check | k | Measured |
|---|---|---|
| logits | 2 | 0.6 u |
| loss at step 0 and the 10 training losses | 24 | up to 10.9 u |
| gradients of the 14 layer tensors, `wte`, `wpe` | 32 | up to 15.7 u |
| gradients of `lnfw`, `lnfb` | 176 | 87.0 u, 23.3 u |

The limits are about 2x the largest error measured. A real bug (wrong layout, missing bias) gives errors of
order 1, which is about 256 u, so the test still catches it.

## Conversion kernel (`dev/cuda/convert_bf16.cu`)

Standalone test and benchmark of the FP32 to BF16 conversion, before it went into the trainer:

```bash
source scripts/g13_env.sh
cd dev/cuda
make convert_bf16
./convert_bf16 1   # kernel 1: one thread per element
./convert_bf16 2   # kernel 2: 4 elements per thread (float4 load, 4 bf16 packed in one 8 byte store), used in the trainer
```

- Correctness: the output is compared bit by bit with a CPU reference (round to nearest even), for random values
  with exponents from 2^-20 to 2^20 (9006 exact ties), special values (+-0, +-inf, NaN, +-FLT_MAX, a denormal),
  four sizes (one of them odd, 2^20 + 3) and four block sizes. Both kernels are bit exact.
- Speed, with the L2 flushed before each call (6 bytes moved per element):

| Size | `cudaMemcpy` D2D | kernel 1 | kernel 2 | kernel 2 vs 1 |
|---|---|---|---|---|
| `wte`, 38.6M elements | 0.806 ms, 384 GB/s | 0.844 ms, 275 GB/s | 0.596 ms, 389 GB/s | 1.42x |
| `att`, 50.3M elements | 1.049 ms, 384 GB/s | 1.099 ms, 275 GB/s | 0.775 ms, 390 GB/s | 1.42x |

Kernel 2 reaches the bandwidth of a device to device copy, so the conversion cannot get faster;
it can only be removed (by keeping the operands in BF16).

## Reproduce the results

From the repo root on the server, with the group scripts:

```bash
source scripts/g13_env.sh
make train_gpt2fp32cu test_gpt2fp32cu

# test output for the test figure
./test_gpt2fp32cu -k 1 -p 1 > results/test_bf16.txt 2>&1

# time per step, memory and losses: 3 runs each (fp32 and tf32 are the group baselines)
scripts/g13_bench.sh fp32 3 -f 0
scripts/g13_bench.sh tf32 3 -f 1
scripts/g13_bench.sh bf16 3 -k 1 -p 1

# kernel time of one training step
scripts/g13_nsys.sh fp32 -f 0
scripts/g13_nsys.sh tf32 -f 1
scripts/g13_nsys.sh bf16 -k 1 -p 1

# full ncu report of the qkv GEMM of layer 0 (launch 0 of a training step)
scripts/g13_ncu.sh k4-qkv matmul_forward_kernel4 0 -f 1
scripts/g13_ncu.sh bf16-qkv nvjet 0 -k 1 -p 1

# DRAM bytes of the 4 forward GEMMs of layer 0
# (--launch-skip 49 skips the 49 forward matmuls of the val batch at step 0)
ncu --clock-control none --kernel-name matmul_forward_kernel4 --launch-skip 49 --launch-count 4 \
    --section SpeedOfLight --metrics dram__bytes_read.sum,dram__bytes_write.sum \
    ./train_gpt2fp32cu -f 1 -v 1000 -s 1000 -m 1 -g 1 > results/ncu/t4_fwd4_kernel4.txt 2>&1
ncu --clock-control none --kernel-name regex:nvjet --launch-skip 49 --launch-count 4 \
    --section SpeedOfLight --metrics dram__bytes_read.sum,dram__bytes_write.sum \
    ./train_gpt2fp32cu -k 1 -p 1 -v 1000 -s 1000 -m 1 -g 1 > results/ncu/t4_fwd4_bf16.txt 2>&1

# figures and tables (needs matplotlib)
python scripts/t4_plots.py
```

`scripts/t4_plots.py` writes `results/figures/t4_*.png` and `results/t4_summary.md`:

| Figure | Content |
|---|---|
| `t4_perf.png` | ms per step and tokens/s (`results/bench.csv`) |
| `t4_loss.png` | train and val loss of run 1, and the difference to FP32 (`results/losses/`) |
| `t4_breakdown.png` | kernel time of one training step by kernel class (`results/nsys/*_kern_sum_1step.csv`) |
| `t4_gemm.png` | time and DRAM bytes of the 4 forward GEMMs of layer 0, `kernel4` vs cuBLAS BF16 (`results/ncu/t4_fwd4_*.txt`) |
| `t4_test.png` | error of each BF16 test check in units of u, with its limit (`results/test_bf16.txt`) |

The `.nsys-rep` and `.ncu-rep` files stay on the server (not in git) and open in the Nsight GUIs.

## Results

One H100 MIG slice 1g.10gb (16 SMs, ~10 GB), CUDA 12.5. These are numbers for the slice, not for a full H100.
Mean of steps 4 to 74, 3 runs each.

| Options | ms/step | tokens/s | vs FP32 | vs TF32 | final val loss | `llmc_mem` / `gpu_mem` |
|---|---|---|---|---|---|---|
| `-f 0` (FP32) | 763.05 | 5368 | 1.00x | 0.52x | 3.4913 | 7858 / 8056 MiB |
| `-f 1` (TF32) | 394.33 | 10387 | 1.94x | 1.00x | 3.4919 | 7858 / 8056 MiB |
| `-k 1 -p 1` (BF16) | **183.62** | **22307** | **4.16x** | **2.15x** | 3.4980 | 8325 / 8524 MiB |

Kernel time of one training step (nsys, ms):

| | FP32 | TF32 | BF16 |
|---|---|---|---|
| `kernel4` (forward linear GEMMs) | 219.2 | 214.8 | 0 |
| cuBLAS GEMMs | 474.3 | 109.8 | 85.4 |
| FP32 to BF16 conversions | 0 | 0 | 20.4 |
| bias kernel | 0 | 0 | 7.0 |
| everything else (softmax, AdamW, layernorm, GELU, ...) | 68.7 | 68.2 | 68.4 |
| **total** | **762.2** | **392.8** | **181.3** |

- The forward pass goes from 256.7 to 70.5 ms (GPU time per NVTX range), the backward pass from 129.3 to 104.8 ms.
- The forward GEMMs of one layer go from 12.56 ms (`kernel4`, ~4.6 TFLOP/s) to 0.84 ms (~67 TFLOP/s),
  and their DRAM traffic from 1050 MB to 230 MB.
- The cost of the design is 27.4 ms per step: 20.4 ms of conversions and 7.0 ms for the separate bias kernel.
- BF16 needs 467 MiB more memory for the two scratch buffers.
- The val loss is 0.19% higher than FP32. The largest difference in train loss is at step 1 (+0.129, the first
  AdamW step, where the update is about lr * sign(gradient) and small gradients can change sign); after that it
  stays below 0.025.

## Limitations

- Only the GEMM operands are BF16. Upstream `train_gpt2.cu` keeps the activations and the weights in BF16,
  which removes the conversions and halves the activation memory, at a larger precision risk.
- The bias is added by a separate kernel, the cuBLASLt epilogue would fuse it into the GEMM.
- The weights are converted in every GEMM call (twice per step). Converting them once per step would save
  only ~2 ms (~1%), because most of the conversion time is the activations.
- The `lnfw` and `lnfb` gradient checks need a wide limit (176 u), so they are weak checks.
- BF16 runs are not bit reproducible: the final val loss varies by ~1e-3 between runs (TF32: 2e-4), probably
  because some cuBLAS BF16 kernels split the K dimension and add the partial sums in a different order.
- The ncu "% of peak" DRAM values are not reliable on a MIG slice (100% is about 273 GB/s, but the conversion
  kernel reaches 389 GB/s, and some kernels show more than 100%), so the analysis uses absolute GB/s.
