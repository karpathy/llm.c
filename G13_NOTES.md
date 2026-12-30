# Group 13 – setup, options and measurement method

Base: karpathy/llm.c master (commit f1e2ace). We work on `train_gpt2_fp32.cu` only.

## 1. Setup on the KTH Jupyter server (once per person)
```bash
./dev/download_starter_pack.sh        # GPT-2 weights, tokenizer, Tiny Shakespeare (~1 GB, not in git)
source scripts/g13_env.sh             # do this in every new terminal, or add it to ~/.bashrc
make train_gpt2fp32cu test_gpt2fp32cu
./test_gpt2fp32cu                     # must end with "overall okay: 1"
```
`g13_env.sh` exists because the server's `/usr/local/cuda` has nvcc 12.5 but no cuBLAS.
It uses cuBLAS 12.8 from `/opt/conda`, creates the `libX.so` links the linker needs in
`~/cublas_link`, and sets `GPU_COMPUTE_CAPABILITY=90` because make can't detect the H100 through MIG.

Platform: H100 80GB HBM3, MIG 1g.10gb (16 SMs, 9984 MiB), driver 580.178.04,
nvcc 12.5.82, cuBLAS/cuBLASLt 12.8.4, Nsight Systems 2024.2.3, Nsight Compute 2024.2.1.

## 2. Trainer options (new ones)
| Option | Meaning | Default |
|---|---|---|
| `-f 0/1` | TF32 Tensor Cores in cuBLAS off/on. `-f 0` = pure FP32 accuracy reference | 1 |
| `-k 0/1/2` | forward matmul: 0 kernel4, 1 cublas (T3), 2 cublasLt (T3) | 0 |
| `-p 0/1` | precision of the linear layer matmuls (forward and backward): 0 fp32, 1 bf16 (T4, needs `-k 1`). Attention stays FP32/TF32, see `README_T4.md` | 0 |
| `-w N` | warm-up steps left out of the timing summary | 3 |

`-k` and `-p` combine. Versions that don't exist yet stop with "not implemented yet".
`kernel4` is plain FP32 in both `-f` settings: TF32 only affects the matmuls already done with cuBLAS.

The test program takes the same `-k` and `-p`: `./test_gpt2fp32cu -k 2 -p 0`.
Its allowed error is `g13_tol` (1e-2, llm.c's value). With `-p 1` it checks the relative error of each tensor
in units of the BF16 roundoff instead (see `README_T4.md`): `./test_gpt2fp32cu -k 1 -p 1`.

## 3. The matmul wrapper
All forward matmuls go through
`matmul_forward(out, gelu_out, inp, weight, bias, B, T, C, OC)`:
- `bias` NULL = no bias (only the final logits matmul).
- `gelu_out` non-NULL = also apply GELU (only the MLP up matmul). `out` must still get the
  value before GELU, because `gelu_backward` needs it.
- A version that fuses GELU writes both and sets `gelu_done = 1`; otherwise the wrapper runs
  the normal GELU kernel afterwards, so the result is the same.
- BF16 (Pol): to start, convert to BF16 inside the wrapper (FP32 in, FP32 out). Moving the
  conversions out is a later optimization. The backward matmuls follow `-p` too; the attention ones stay
  FP32/TF32, because converting the T x T attention matrix costs more than the TF32 GEMM (see `README_T4.md`).

## 4. Measurement method
- Validation only at the start and end, sampling only at the end (`-v 100000 -s 100000`):
  no pauses between timed steps. Validation doesn't change training, so losses are the same.
- Step time = host time (`clock_gettime`) around data loading, forward, backward and AdamW,
  ending with `cudaDeviceSynchronize()`. First 3 steps excluded, mean over steps 4–74.
- 3 runs per configuration. Report mean and standard deviation.
- Every run prints one `RESULT` line: TF32, impl, precision, mean_ms, std_ms, tok_per_s,
  two memory numbers, first and final validation loss, final training loss.
- Memory: `llmc_mem_mib` = llm.c's own buffers (weights, gradients, AdamW m/v, activations,
  activation gradients, and with `-p 1` the BF16 GEMM operands). `gpu_mem_mib` = highest device memory in
  use (cudaMemGetInfo) after any step, incl. cuBLAS workspace and CUDA context — Joan's number.
- One tool per kind of number: times from `g13_bench.sh`, % time per kernel from nsys,
  hardware metrics (bandwidth, FLOP/s, % of peak) from ncu. ncu can't lock clocks on MIG
  (`--clock-control none`), so don't take times from ncu.

## 5. Scripts
```bash
scripts/g13_bench.sh tf32 3 -f 1                       # baseline, 3 runs
scripts/g13_bench.sh fp32 3 -f 0                       # pure FP32 reference
scripts/g13_nsys.sh  tf32 -f 1                         # kernel table, steps 4-74 only
scripts/g13_ncu.sh   softmax softmax_forward_kernel5 -f 1     # first 3 launches after warm-up
scripts/g13_ncu.sh   k4-fc matmul_forward_kernel4 2 -f 1      # only launch 2 (layer 0 MLP up)
```
Forward matmul order per step: L0 qkv(0) attproj(1) fc(2) fcproj(3), L1 qkv(4) … logits(48).

| Output | Where | In git? |
|---|---|---|
| One row per run | `results/bench.csv` | yes |
| Training loss per step | `results/losses/*.txt` | yes |
| Full run logs | `results/logs/*.log` | no (on the server) |
| nsys / ncu reports | `results/nsys/*.nsys-rep`, `results/ncu/*.ncu-rep` | no (large) |
| nsys / ncu CSV summaries | `results/nsys/*.csv`, `results/ncu/*.csv` | yes |

Commit your code before final measurements: the CSV records the commit, with `+dirty`
if there were uncommitted changes.
