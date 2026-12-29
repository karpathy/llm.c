/*
Kernels to convert fp32 to bf16 (round to nearest even).
They prepare the bf16 operands for cublasGemmEx.

version 1: one thread per element
version 2: each thread converts 4 elements (16-byte load, 8-byte store)
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU reference

int is_nan_bf16(unsigned short b) {
    return (b & 0x7f80) == 0x7f80 && (b & 0x007f) != 0;
}

// round to nearest even on the raw bits
unsigned short float_to_bf16_bits(float x) {
    unsigned int u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffff) > 0x7f800000) {
        return 0x7fc0; // nan
    }
    u += 0x7fff + ((u >> 16) & 1);
    return (unsigned short)(u >> 16);
}

// random values with exponents from 2^-20 to 2^20
float* make_random_wide(int n) {
    float* x = make_random_float(n);
    for (int i = 0; i < n; i++) {
        x[i] = ldexpf(x[i], rand() % 41 - 20);
    }
    return x;
}

// ----------------------------------------------------------------------------
// GPU kernels

// one thread per element
__global__ void convert_bf16_kernel1(__nv_bfloat16* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(inp[i]);
    }
}

// each thread converts 4 elements
__global__ void convert_bf16_kernel2(__nv_bfloat16* out, const float* inp, int N) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N) {
        float4 v = *(const float4*)(inp + i);
        unsigned int b0 = __bfloat16_as_ushort(__float2bfloat16(v.x));
        unsigned int b1 = __bfloat16_as_ushort(__float2bfloat16(v.y));
        unsigned int b2 = __bfloat16_as_ushort(__float2bfloat16(v.z));
        unsigned int b3 = __bfloat16_as_ushort(__float2bfloat16(v.w));
        // pack 4 bf16 into 8 bytes, first element in the low bits
        uint2 packed;
        packed.x = b0 | (b1 << 16);
        packed.y = b2 | (b3 << 16);
        *(uint2*)(out + i) = packed;
    } else {
        // last 1 to 3 elements
        for (int k = i; k < N; k++) {
            out[k] = __float2bfloat16(inp[k]);
        }
    }
}

// ----------------------------------------------------------------------------
// launchers

void convert_bf16(int kernel_num, __nv_bfloat16* out, const float* inp, int N, int block_size) {
    if (kernel_num == 1) {
        convert_bf16_kernel1<<<ceil_div(N, block_size), block_size>>>(out, inp, N);
    } else if (kernel_num == 2) {
        convert_bf16_kernel2<<<ceil_div(N, block_size * 4), block_size>>>(out, inp, N);
    } else {
        printf("invalid kernel number %d\n", kernel_num);
        exit(EXIT_FAILURE);
    }
    cudaCheck(cudaGetLastError());
}

// device to device copy, used as the bandwidth reference
void copy_d2d(float* dst, const float* src, int N) {
    cudaCheck(cudaMemcpyAsync(dst, src, (size_t)N * sizeof(float), cudaMemcpyDeviceToDevice));
}

// ----------------------------------------------------------------------------
// checks

// compare gpu bits to the cpu reference, stop at the first mismatches
void check_bits(const unsigned short* gpu, const unsigned short* ref, int N, const char* name, int block_size) {
    int nfaults = 0;
    for (int i = 0; i < N; i++) {
        int same = gpu[i] == ref[i] || (is_nan_bf16(gpu[i]) && is_nan_bf16(ref[i]));
        if (!same) {
            printf("MISMATCH %s block %d at %d: gpu 0x%04x ref 0x%04x\n", name, block_size, i, gpu[i], ref[i]);
            nfaults++;
            if (nfaults >= 10) { break; }
        }
    }
    if (nfaults > 0) { exit(EXIT_FAILURE); }
}

// ----------------------------------------------------------------------------

int main(int argc, char** argv) {
    setup_main();

    int kernel_num = 2;
    if (argc > 1) { kernel_num = atoi(argv[1]); }
    printf("kernel %d\n", kernel_num);

    // sizes from gpt2 124M with B=4, T=1024
    const char* names[] = {"qkvw", "wte", "att", "odd"};
    int sizes[] = {768 * 2304, 50304 * 768, 4 * 12 * 1024 * 1024, (1 << 20) + 3};
    int num_sizes = 4;
    int max_n = 4 * 12 * 1024 * 1024;
    int block_sizes[] = {128, 256, 512, 1024};
    int num_blocks = 4;

    // input: wide random values
    float* inp = make_random_wide(max_n);
    unsigned short* ref = (unsigned short*)malloc(max_n * sizeof(unsigned short));
    unsigned short* out = (unsigned short*)malloc((max_n + 1) * sizeof(unsigned short));
    int ties = 0;
    for (int i = 0; i < max_n; i++) {
        ref[i] = float_to_bf16_bits(inp[i]);
        unsigned int u;
        memcpy(&u, &inp[i], sizeof(u));
        if ((u & 0xffff) == 0x8000) { ties++; }
    }
    printf("exact ties in the input: %d\n", ties);

    // one extra element after the end, to catch out of bounds writes
    float* d_inp;
    float* d_copy;
    __nv_bfloat16* d_out;
    cudaCheck(cudaMalloc(&d_inp, max_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_copy, max_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, (max_n + 1) * sizeof(__nv_bfloat16)));
    cudaCheck(cudaMemcpy(d_inp, inp, max_n * sizeof(float), cudaMemcpyHostToDevice));

    // special values, printed one by one
    float special[] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, FLT_MAX, -FLT_MAX,
                       1e-40f, 1.00390625f, 1.01171875f, 3.14159265f, -1.00586f};
    int num_special = sizeof(special) / sizeof(float);
    float* d_special;
    cudaCheck(cudaMalloc(&d_special, num_special * sizeof(float)));
    cudaCheck(cudaMemcpy(d_special, special, num_special * sizeof(float), cudaMemcpyHostToDevice));
    convert_bf16(kernel_num, d_out, d_special, num_special, 128);
    cudaCheck(cudaMemcpy(out, d_out, num_special * sizeof(unsigned short), cudaMemcpyDeviceToHost));
    printf("\nspecial values:\n");
    for (int i = 0; i < num_special; i++) {
        unsigned short r = float_to_bf16_bits(special[i]);
        int same = out[i] == r || (is_nan_bf16(out[i]) && is_nan_bf16(r));
        printf("%14g -> gpu 0x%04x ref 0x%04x %s\n", special[i], out[i], r, same ? "ok" : "MISMATCH");
    }
    cudaCheck(cudaFree(d_special));

    // correctness for every size and block size
    printf("\ncorrectness:\n");
    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        for (int b = 0; b < num_blocks; b++) {
            cudaCheck(cudaMemset(d_out, 0, (max_n + 1) * sizeof(__nv_bfloat16)));
            convert_bf16(kernel_num, d_out, d_inp, n, block_sizes[b]);
            cudaCheck(cudaMemcpy(out, d_out, (n + 1) * sizeof(unsigned short), cudaMemcpyDeviceToHost));
            check_bits(out, ref, n, names[s], block_sizes[b]);
            if (out[n] != 0) {
                printf("OUT OF BOUNDS write %s block %d\n", names[s], block_sizes[b]);
                exit(EXIT_FAILURE);
            }
        }
        printf("%-5s n=%9d bit exact for all block sizes\n", names[s], n);
    }

    // timing, L2 is flushed before every call by benchmark_kernel
    printf("\nbenchmark (bytes = 4 read + 2 written per element):\n");
    int repeats = 100;
    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        float copy_ms = benchmark_kernel(repeats, copy_d2d, d_copy, d_inp, n);
        double copy_gbs = 2.0 * n * sizeof(float) / copy_ms / 1e6;
        printf("%-5s n=%9d | memcpy d2d       %.4f ms | %7.1f GB/s\n", names[s], n, copy_ms, copy_gbs);
        for (int b = 0; b < num_blocks; b++) {
            float ms = benchmark_kernel(repeats, convert_bf16, kernel_num, d_out, d_inp, n, block_sizes[b]);
            double gbs = 6.0 * n / ms / 1e6;
            printf("%-5s n=%9d | block %4d       %.4f ms | %7.1f GB/s | %5.1f%% of memcpy\n",
                   names[s], n, block_sizes[b], ms, gbs, 100.0 * gbs / copy_gbs);
        }
    }

    free(inp);
    free(ref);
    free(out);
    cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_copy));
    cudaCheck(cudaFree(d_out));
    return 0;
}
