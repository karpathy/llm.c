#define TESTING
#include "train_gpt2_fp32.cu"

// Group 13: allowed absolute error vs the PyTorch reference. 1e-2 is llm.c's original value.
// BF16 will need a larger value: to be decided by Pol (T4) from measured errors.
static float g13_tol = 1e-2f;

// poor man's tensor checker
int check_tensor(float *a, float *b, int n, const char* label) {
    int print_upto = 5;
    int ok = 1;
    printf("%s\n", label);
    for (int i = 0; i < n; i++) {
        if (fabsf(a[i] - b[i]) <= g13_tol) {
            if (i < print_upto) { printf("OK "); }
        } else {
            if (i < print_upto) { printf("NOT OK "); }
            ok = 0;
        }
        if (i < print_upto) { printf("%f %f\n", a[i], b[i]); }
    }
    // print the final result
    if (ok) {
        printf("TENSOR OK\n");
    } else {
        printf("TENSOR NOT OK\n");
    }
    return ok;
}

// bf16 unit roundoff, in bf16 mode the limits are k * u
const double bf16_u = 1.0 / 256.0;
// k is about 2x the largest relative error measured with bf16, a real bug gives ~256 u
const double k_logits = 2.0;
const double k_loss = 24.0;
const double k_grads = 32.0;
// the final layernorm grads come right after the large logits (up to ~333) and are much noisier
const double k_lnf = 176.0;

// prints a relative error in units of u and checks it against k * u
int check_rel(double rel, double k) {
    int ok = rel <= k * bf16_u;
    printf(" | %6.1f u (limit %5.1f u) %s", rel / bf16_u, k, ok ? "OK" : "NOT OK");
    return ok;
}

// fp32 mode: absolute g13_tol, bf16 mode: relative k_loss * u
int loss_ok(float loss, float ref) {
    if (matmul_precision == MATMUL_PREC_BF16) {
        return fabs(loss - ref) / fabs(ref) <= k_loss * bf16_u;
    }
    return fabsf(loss - ref) < g13_tol;
}

// relative error of a loss in units of u
double loss_rel_u(float loss, float ref) {
    return fabs(loss - ref) / fabs(ref) / bf16_u;
}

// error of the gradients per parameter tensor, checked in bf16 mode
int grad_error_report(const float* a, const float* b, const size_t* sizes, float tol) {
    const char* names[NUM_PARAMETER_TENSORS] = {"wte", "wpe", "ln1w", "ln1b", "qkvw", "qkvb",
        "attprojw", "attprojb", "ln2w", "ln2b", "fcw", "fcb", "fcprojw", "fcprojb", "lnfw", "lnfb"};
    size_t offset = 0;
    int ok = 1;
    printf("gradient error per tensor (tolerance %.1e):\n", tol);
    for (int t = 0; t < NUM_PARAMETER_TENSORS; t++) {
        float max_abs = 0.0f;
        float max_ref = 0.0f;
        double sum_err = 0.0;
        double sum_ref = 0.0;
        size_t over = 0;
        for (size_t i = offset; i < offset + sizes[t]; i++) {
            float err = fabsf(a[i] - b[i]);
            max_abs = fmaxf(max_abs, err);
            max_ref = fmaxf(max_ref, fabsf(b[i]));
            sum_err += err;
            sum_ref += fabsf(b[i]);
            if (err > tol) { over++; }
        }
        // relative error of the whole tensor, safe when single values are near zero
        double rel = sum_ref > 0.0 ? sum_err / sum_ref : 0.0;
        printf("%-8s n=%9zu | max abs err %.2e | max |ref| %.2e | rel err %.2e | over tol %zu",
               names[t], sizes[t], max_abs, max_ref, rel, over);
        if (matmul_precision == MATMUL_PREC_BF16) {
            int is_lnf = strcmp(names[t], "lnfw") == 0 || strcmp(names[t], "lnfb") == 0;
            ok = check_rel(rel, is_lnf ? k_lnf : k_grads) && ok;
        }
        printf("\n");
        offset += sizes[t];
    }
    return ok;
}

// error of all the logits, skipping the padded columns, checked in bf16 mode
int logits_error_report(const float* calc, const float* ref, int BT, int V, int Vp, float tol) {
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    double sum_err = 0.0;
    double sum_ref = 0.0;
    size_t over = 0;
    for (int bt = 0; bt < BT; bt++) {
        for (int v = 0; v < V; v++) {
            float err = fabsf(calc[bt * Vp + v] - ref[bt * V + v]);
            max_abs = fmaxf(max_abs, err);
            max_ref = fmaxf(max_ref, fabsf(ref[bt * V + v]));
            sum_err += err;
            sum_ref += fabsf(ref[bt * V + v]);
            if (err > tol) { over++; }
        }
    }
    double rel = sum_ref > 0.0 ? sum_err / sum_ref : 0.0;
    printf("logits n=%d | max abs err %.2e | max |ref| %.2e | rel err %.2e | over tol %zu",
           BT * V, max_abs, max_ref, rel, over);
    int ok = 1;
    if (matmul_precision == MATMUL_PREC_BF16) {
        ok = check_rel(rel, k_logits);
    }
    printf("\n");
    return ok;
}

int main(int argc, char *argv[]) {

    // Group 13: same -k / -p options as the trainer, so every version can be tested
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "-k") == 0) { matmul_fwd_impl = atoi(argv[i+1]); }
        else if (strcmp(argv[i], "-p") == 0) { matmul_precision = atoi(argv[i+1]); }
        else { fprintf(stderr, "usage: %s [-k impl] [-p precision]\n", argv[0]); exit(EXIT_FAILURE); }
    }
    // in bf16 mode the checks use the relative error of each tensor, limit k * u (see k_logits and the others)
    printf("matmul_forward impl: %s, precision: %s, tolerance: %s\n",
           matmul_fwd_impl_name(matmul_fwd_impl), matmul_precision_name(matmul_precision),
           matmul_precision == MATMUL_PREC_BF16 ? "relative, k * u" : "1e-2 absolute");

    // set up the device
    int deviceIdx = 0;
    cudaCheck(cudaSetDevice(deviceIdx));
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceIdx);
    printf("[System]\n");
    printf("Device %d: %s\n", deviceIdx, deviceProp.name);

    // setup cuBLAS and cuBLASLt
    cublasCheck(cublasCreate(&cublas_handle));
    // TF32 precision is equivalent to torch.set_float32_matmul_precision('high')
    int enable_tf32 = deviceProp.major >= 8 ? 1 : 0;
    enable_tf32 = 0; // NOTE: disable TF32 for testing!!!
    printf("enable_tf32: %d\n", enable_tf32);
    cublas_compute_type = enable_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasMath_t cublas_math_mode = enable_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH;
    cublasCheck(cublasSetMathMode(cublas_handle, cublas_math_mode));

    // build the GPT-2 model from a checkpoint
    GPT2 model;
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");

    // int C = model.config.channels;
    int V = model.config.vocab_size;
    int Vp = model.config.padded_vocab_size;
    int maxT = model.config.max_seq_len;
    // int L = model.config.num_layers;

    // load additional information that we will use for debugging and error checking
    FILE *state_file = fopenCheck("gpt2_124M_debug_state.bin", "rb");
    int state_header[256];
    freadCheck(state_header, sizeof(int), 256, state_file);
    if (state_header[0] != 20240327) { printf("Bad magic state file\n"); exit(EXIT_FAILURE); }
    if (state_header[1] != 2) {
        fprintf(stderr, "Bad version in state file\n");
        fprintf(stderr, "---> HINT: try to re-run `python train_gpt2.py`\n");
        exit(EXIT_FAILURE);
    }
    int B = state_header[2]; // batch size, e.g. 4
    int T = state_header[3]; // time / sequence length (e.g. 64, up to maxT)
    assert(0 <= T && T <= maxT);
    printf("[State]\n");
    printf("batch_size: %d\n", B);
    printf("seq_len: %d\n", T);

    ParameterTensors expected_grads; // will be read from file (from PyTorch)
    ParameterTensors calculated_grads; // will be calculated by us
    float* expected_grads_memory = malloc_and_point_parameters(&expected_grads, model.param_sizes, 0);
    float* calculated_grads_memory = malloc_and_point_parameters(&calculated_grads, model.param_sizes, 0);

    // inputs and expected outputs, only used for error checking
    int* x = (int*)mallocCheck(B * T * sizeof(int));
    int* y = (int*)mallocCheck(B * T * sizeof(int));
    float* expected_logits = (float*) mallocCheck(B * T * V * sizeof(float));
    float* expected_loss = (float*) mallocCheck(1 * sizeof(float));

    // read reference information from Python
    freadCheck(x, sizeof(int), B*T, state_file);
    freadCheck(y, sizeof(int), B*T, state_file);
    freadCheck(expected_logits, sizeof(float), B*T*V, state_file);
    freadCheck(expected_loss, sizeof(float), 1, state_file);
    freadCheck(expected_grads_memory, sizeof(float), model.num_parameters, state_file);
    fcloseCheck(state_file);

    // overall OK signal for the test
    int allok = 1;

    // First, do target-free forward pass to validate logits
    gpt2_forward(&model, x, NULL, B, T);
    // at this point, target should be equal to expected_logits, let's compare
    // copy logits to CPU so we can compare them
    float* logits_cpu = (float*)mallocCheck(B * T * Vp * sizeof(float));
    cudaCheck(cudaMemcpy(logits_cpu, model.acts.output, B * T * Vp * sizeof(float), cudaMemcpyDeviceToHost));

    // compare the output logits from the forward pass
    // also careful that we don't access and compare the padded columns of logits
    int logits_ok = 1;
    float max_diff = 0.0f;
    for (int bt = 0; bt < B*T; bt++) {
        for (int v = 0; v < V; v++) {
            int i = bt * Vp + v; // linearized index
            if (i < 10) {
                printf("%f, %f\n", expected_logits[i], logits_cpu[i]);
            }
            float diff = fabsf(expected_logits[bt*V + v] - logits_cpu[i]);
            max_diff = fmaxf(max_diff, diff);
            // in bf16 mode the logits are checked by logits_error_report
            if (matmul_precision != MATMUL_PREC_BF16 && diff >= g13_tol) {
                printf("MISMATCH AT INDEX %d,%d: ", bt, v);
                printf("%f %f\n", expected_logits[bt*V + v], logits_cpu[i]);
                logits_ok = 0;
                bt = B*T; // to break out of both loops
                break;
            }
        }
    }
    logits_ok = logits_error_report(logits_cpu, expected_logits, B * T, V, Vp, g13_tol) && logits_ok;
    allok = allok && logits_ok;
    if(!logits_ok) { printf("NOT "); }
    printf("OK (LOGITS)\n");

    // let's do 10 training iterations, following the pytorch code
    float losses[10];
    for (int step = 0; step < 10; step++) {
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        gpt2_forward(&model, x, y, B, T);
        gpt2_zero_grad(&model);
        gpt2_backward(&model);
        clock_gettime(CLOCK_MONOTONIC, &end);
        double time_elapsed_s = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

        if (step == 0) {
            // error checking at step 0 for reference activations
            free(logits_cpu);

            // compare the achieved loss
            if (!loss_ok(model.mean_loss, *expected_loss)) {
                printf("LOSS MISMATCH: %f %f (%.1f u)\n", model.mean_loss, *expected_loss, loss_rel_u(model.mean_loss, *expected_loss));
                allok = 0;
            } else {
                printf("LOSS OK: %f %f (%.1f u)\n", model.mean_loss, *expected_loss, loss_rel_u(model.mean_loss, *expected_loss));
            }

            // and now compare the gradients on the parameters
            // cudaMemcpy(calculated_grads.lnfw, model.grads.lnfw, C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.lnfb, model.grads.lnfb, C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.fcprojw, model.grads.fcprojw, L * C * 4*C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.fcprojb, model.grads.fcprojb, L * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.fcw, model.grads.fcw, L * 4*C * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.fcb, model.grads.fcb, L * 4*C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.ln2w, model.grads.ln2w, L * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.ln2b, model.grads.ln2b, L * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.attprojw, model.grads.attprojw, L * C * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.attprojb, model.grads.attprojb, L * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.qkvw, model.grads.qkvw, L * 3*C * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.qkvb, model.grads.qkvb, L * 3*C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.ln1w, model.grads.ln1w, L * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.ln1b, model.grads.ln1b, L * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.wte, model.grads.wte, V * C * sizeof(float), cudaMemcpyDeviceToHost);
            // cudaMemcpy(calculated_grads.wpe, model.grads.wpe, maxT * C * sizeof(float), cudaMemcpyDeviceToHost);
            // check_tensor(calculated_grads.lnfb, expected_grads.lnfb, C, "lnfb");
            // check_tensor(calculated_grads.lnfw, expected_grads.lnfw, C, "lnfw");
            // check_tensor(calculated_grads.fcprojw, expected_grads.fcprojw, L * C * 4*C, "fcprojw");
            // check_tensor(calculated_grads.fcprojb, expected_grads.fcprojb, L * C, "fcprojb");
            // check_tensor(calculated_grads.fcw, expected_grads.fcw, L * 4*C * C, "fcw");
            // check_tensor(calculated_grads.fcb, expected_grads.fcb, L * 4*C, "fcb");
            // check_tensor(calculated_grads.ln2w, expected_grads.ln2w, L * C, "ln2w");
            // check_tensor(calculated_grads.ln2b, expected_grads.ln2b, L * C, "ln2b");
            // check_tensor(calculated_grads.attprojw, expected_grads.attprojw, L * C * C, "attprojw");
            // check_tensor(calculated_grads.attprojb, expected_grads.attprojb, L * C, "attprojb");
            // check_tensor(calculated_grads.qkvw, expected_grads.qkvw, L * 3*C * C, "qkvw");
            // check_tensor(calculated_grads.qkvb, expected_grads.qkvb, L * 3*C, "qkvb");
            // check_tensor(calculated_grads.ln1w, expected_grads.ln1w, L * C, "ln1w");
            // check_tensor(calculated_grads.ln1b, expected_grads.ln1b, L * C, "ln1b");
            // check_tensor(calculated_grads.wte, expected_grads.wte, V * C, "wte");
            // check_tensor(calculated_grads.wpe, expected_grads.wpe, maxT * C, "wpe");

            // compare the gradients ona the parameters all at once
            cudaMemcpy(calculated_grads_memory, model.grads_memory, model.num_parameters * sizeof(float), cudaMemcpyDeviceToHost);
            // the grads now count for allok, element wise in fp32 mode, per tensor in bf16 mode
            if (matmul_precision != MATMUL_PREC_BF16) {
                allok = allok & check_tensor(calculated_grads_memory, expected_grads_memory, model.num_parameters, "grads");
            }
            allok = allok & grad_error_report(calculated_grads_memory, expected_grads_memory, model.param_sizes, g13_tol);
        }

        gpt2_update(&model, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.01f, step+1);

        // print the timing information at the end
        printf("step %d: loss %f (took %f ms)\n", step, model.mean_loss, time_elapsed_s * 1000);
        losses[step] = model.mean_loss;
    }

    // expected losses are as follows, from Python
    float expected_losses[10] = {
        5.270007133483887f,
        4.059706687927246f,
        3.3751230239868164f,
        2.8007826805114746f,
        2.315382242202759f,
        1.8490285873413086f,
        1.3946564197540283f,
        0.9991465210914612f,
        0.6240804195404053f,
        0.37651097774505615f
    };

    // compare
    for (int i = 0; i < 10; i++) {
        if (!loss_ok(losses[i], expected_losses[i])) {
            printf("LOSS MISMATCH AT STEP %d: %f %f (%.1f u)\n", i, losses[i], expected_losses[i], loss_rel_u(losses[i], expected_losses[i]));
            allok = 0;
        } else {
            printf("loss ok at step %d: %f %f (%.1f u)\n", i, losses[i], expected_losses[i], loss_rel_u(losses[i], expected_losses[i]));
        }
    }

    // final approval
    printf("overall okay: %d\n", allok);

    // free everything
    free(x);
    free(y);
    free(expected_logits);
    free(expected_loss);
    free(expected_grads_memory);
    free(calculated_grads_memory);
    gpt2_free(&model);
    cublasCheck(cublasDestroy(cublas_handle));

    return 0;
}