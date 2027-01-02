#define TESTING
#include "train_gpt2.c"

// poor man's tensor checker
int check_tensor(float *a, float *b, int n, const char* label) {
    int print_upto = 5;
    int ok = 1;
    float maxdiff = 0.0f;
    float tol = 2e-2f;
    printf("%s\n", label);
    for (int i = 0; i < n; i++) {
        // look at the diffence at position i of these two tensors
        float diff = fabsf(a[i] - b[i]);

        // keep track of the overall error
        ok = ok && (diff <= tol);
        if (diff > maxdiff) { maxdiff = diff; }

        // for the first few elements of each tensor, pretty print
        // the actual numbers, so we can do a visual, qualitative proof/assessment
        if (i < print_upto) {
            if (diff <= tol) {
                if (i < print_upto) { printf("OK "); }
            } else {
                if (i < print_upto) { printf("NOT OK "); }
            }
            printf("%f %f\n", a[i], b[i]);
        }
    }
    // print the final result for this tensor
    if (ok) {
        printf("TENSOR OK, maxdiff = %e\n", maxdiff);
    } else {
        printf("TENSOR NOT OK, maxdiff = %e\n", maxdiff);
    }
    return ok;
}

static int test_matmul_edge_cases(void) {
    // Cover tiled blocks, O_BLK=64 and I_BLK=256 boundaries, non-multiple tails,
    // NULL vs non-NULL bias/dbias, and non-zero initial gradient accumulation.
    const int cases[][5] = {
        {1, 1, 1, 1, 1},
        {1, 1, 1, 1, 0},
        {1, 7, 17, 65, 1},
        {1, 7, 17, 65, 0},
        {2, 4, 17, 65, 1},
        {2, 4, 260, 68, 1},
        {2, 4, 260, 68, 0},
        {2, 5, 270, 70, 1},
        {2, 5, 270, 70, 0},
    };
    int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    int ok = 1;
    for (int ci = 0; ci < ncases; ci++) {
        int B = cases[ci][0], T = cases[ci][1], C = cases[ci][2], OC = cases[ci][3], use_bias = cases[ci][4];
        int BT = B * T;
        float* inp = (float*)mallocCheck((size_t)BT * C * sizeof(float));
        float* weight = (float*)mallocCheck((size_t)OC * C * sizeof(float));
        float* bias = use_bias ? (float*)mallocCheck((size_t)OC * sizeof(float)) : NULL;
        float* out = (float*)mallocCheck((size_t)BT * OC * sizeof(float));
        float* out_ref = (float*)mallocCheck((size_t)BT * OC * sizeof(float));
        float* dout = (float*)mallocCheck((size_t)BT * OC * sizeof(float));
        float* dinp = (float*)mallocCheck((size_t)BT * C * sizeof(float));
        float* dinp_ref = (float*)mallocCheck((size_t)BT * C * sizeof(float));
        float* dweight = (float*)mallocCheck((size_t)OC * C * sizeof(float));
        float* dweight_ref = (float*)mallocCheck((size_t)OC * C * sizeof(float));
        float* dbias = use_bias ? (float*)mallocCheck((size_t)OC * sizeof(float)) : NULL;
        float* dbias_ref = use_bias ? (float*)mallocCheck((size_t)OC * sizeof(float)) : NULL;

        for (int i = 0; i < BT * C; i++) {
            inp[i] = ((float)((i * 37 + ci * 13) % 97) - 48.0f) * 0.02f;
            dinp[i] = dinp_ref[i] = ((float)((i * 19 + 5) % 53) - 26.0f) * 0.01f;
        }
        for (int i = 0; i < OC * C; i++) {
            weight[i] = ((float)((i * 29 + ci * 7) % 89) - 44.0f) * 0.02f;
            dweight[i] = dweight_ref[i] = ((float)((i * 17 + 3) % 47) - 23.0f) * 0.01f;
        }
        for (int i = 0; i < BT * OC; i++) {
            dout[i] = ((float)((i * 41 + ci * 11) % 83) - 41.0f) * 0.02f;
        }
        if (use_bias) {
            for (int o = 0; o < OC; o++) {
                bias[o] = ((float)((o * 23 + 1) % 61) - 30.0f) * 0.02f;
                dbias[o] = dbias_ref[o] = ((float)((o * 13 + 7) % 43) - 21.0f) * 0.01f;
            }
        }

        matmul_forward(out, inp, weight, bias, B, T, C, OC);
        matmul_forward_naive(out_ref, inp, weight, bias, B, T, C, OC);
        for (int i = 0; i < BT * OC; i++) {
            if (fabsf(out[i] - out_ref[i]) > 1e-4f) {
                printf("MATMUL_FWD MISMATCH case %d idx %d: %f vs %f\n", ci, i, out[i], out_ref[i]);
                ok = 0;
                break;
            }
        }

        matmul_backward(dinp, dweight, dbias, dout, inp, weight, B, T, C, OC);
        for (int bt = 0; bt < BT; bt++) {
            for (int o = 0; o < OC; o++) {
                float d = dout[(size_t)bt * OC + o];
                if (use_bias) dbias_ref[o] += d;
                for (int i = 0; i < C; i++) {
                    dinp_ref[(size_t)bt * C + i] += weight[(size_t)o * C + i] * d;
                    dweight_ref[(size_t)o * C + i] += inp[(size_t)bt * C + i] * d;
                }
            }
        }
        for (int i = 0; i < BT * C; i++) {
            if (fabsf(dinp[i] - dinp_ref[i]) > 1e-4f) {
                printf("MATMUL_BWD DINP MISMATCH case %d idx %d: %f vs %f\n", ci, i, dinp[i], dinp_ref[i]);
                ok = 0;
                break;
            }
        }
        for (int i = 0; i < OC * C; i++) {
            if (fabsf(dweight[i] - dweight_ref[i]) > 1e-4f) {
                printf("MATMUL_BWD DWEIGHT MISMATCH case %d idx %d: %f vs %f\n", ci, i, dweight[i], dweight_ref[i]);
                ok = 0;
                break;
            }
        }
        if (use_bias) {
            for (int o = 0; o < OC; o++) {
                if (fabsf(dbias[o] - dbias_ref[o]) > 1e-4f) {
                    printf("MATMUL_BWD DBIAS MISMATCH case %d idx %d: %f vs %f\n", ci, o, dbias[o], dbias_ref[o]);
                    ok = 0;
                    break;
                }
            }
        }

        free(inp); free(weight); free(bias); free(out); free(out_ref); free(dout);
        free(dinp); free(dinp_ref); free(dweight); free(dweight_ref); free(dbias); free(dbias_ref);
    }
    printf("matmul edge cases ok: %d\n", ok);
    return ok;
}

int main(int argc, char *argv[]) {

    // build the GPT-2 model from a checkpoint
    GPT2 model;
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");

    int C = model.config.channels;
    int V = model.config.vocab_size;
    int Vp = model.config.padded_vocab_size;
    int maxT = model.config.max_seq_len;
    int L = model.config.num_layers;

    // load additional information that we will use for debugging and error checking
    FILE *state_file = fopen("gpt2_124M_debug_state.bin", "rb");
    if (state_file == NULL) { printf("Error opening state file\n"); return 1; }
    int state_header[256];
    freadCheck(state_header, sizeof(int), 256, state_file);
    if (state_header[0] != 20240327) { printf("Bad magic state file\n"); return 1; }
    if (state_header[1] != 2) {
        printf("Bad version in state file\n");
        printf("---> HINT: try to re-run `python train_gpt2.py`\n");
        return 1;
    }
    int B = state_header[2]; // batch size, e.g. 4
    int T = state_header[3]; // time / sequence length (e.g. 64, up to maxT)
    printf("[State]\n");
    printf("batch_size: %d\n", B);
    printf("seq_len: %d\n", T);

    ParameterTensors expected_grads;
    float* expected_grads_memory = malloc_and_point_parameters(&expected_grads, model.param_sizes);

    // inputs and expected outputs, only used for error checking
    int* x = (int*) malloc(B * T * sizeof(int));
    int* y = (int*) malloc(B * T * sizeof(int));
    float* expected_logits = (float*) malloc(B * T * V * sizeof(float));
    float* expected_loss = (float*) malloc(1 * sizeof(float));

    // read reference information from Python
    freadCheck(x, sizeof(int), B*T, state_file);
    freadCheck(y, sizeof(int), B*T, state_file);
    freadCheck(expected_logits, sizeof(float), B*T*V, state_file);
    freadCheck(expected_loss, sizeof(float), 1, state_file);
    freadCheck(expected_grads_memory, sizeof(float), model.num_parameters, state_file);
    fcloseCheck(state_file);

    // overall OK signal for the test
    int allok = test_matmul_edge_cases();

    // let's do 10 training iterations, following the pytorch code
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
    for (int step = 0; step < 10; step++) {

        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);

        gpt2_forward(&model, x, y, B, T);
        gpt2_zero_grad(&model);
        gpt2_backward(&model);

        clock_gettime(CLOCK_MONOTONIC, &end);
        double time_elapsed_s = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

        if (step == 0) {
            // error checking at step 0 for reference activations/gradients
            // at this point, target should be equal to expected_logits, let's compare
            int logits_ok = 1;
            float* calculated_logits = model.acts.logits;
            float max_diff = 0.0f;
            for (int bt = 0; bt < B*T; bt++) {
                for (int v = 0; v < V; v++) { // note we only loop to V (ignoring padding)
                    int i = bt * Vp + v; // linearized index, using Vp
                    if (i < 10) {
                        printf("%f, %f\n", expected_logits[i], calculated_logits[i]);
                    }
                    float diff = fabsf(expected_logits[bt*V + v] - calculated_logits[i]);
                    max_diff = fmaxf(max_diff, diff);
                    if (diff >= 1e-2f) {
                        printf("MISMATCH AT INDEX %d,%d: ", bt, v);
                        printf("%f %f\n", expected_logits[bt*V + v], calculated_logits[i]);
                        logits_ok = 0;
                        bt = B*T; // to break out of both loops
                        break;
                    }
                }
            }
            if(!logits_ok) { printf("NOT "); }
            printf("OK (LOGITS), max_diff = %e\n", max_diff);
            allok = allok && logits_ok;

            // compare the achieved loss
            if (fabsf(model.mean_loss - *expected_loss) >= 1e-2) {
                printf("LOSS MISMATCH: %f %f\n", model.mean_loss, *expected_loss);
                allok = 0;
            } else {
                printf("LOSS OK: %f %f\n", model.mean_loss, *expected_loss);
            }

            // finally check all the gradients
            int gradoks[16];
            ParameterTensors grads = model.grads;
            gradoks[0] = check_tensor(grads.wte, expected_grads.wte, V*C, "dwte");
            gradoks[1] = check_tensor(grads.wpe, expected_grads.wpe, maxT*C, "dwpe");
            gradoks[2] = check_tensor(grads.ln1w, expected_grads.ln1w, L*C, "dln1w");
            gradoks[3] = check_tensor(grads.ln1b, expected_grads.ln1b, L*C, "dln1b");
            gradoks[4] = check_tensor(grads.qkvw, expected_grads.qkvw, L*3*C*C, "dqkvw");
            gradoks[5] = check_tensor(grads.qkvb, expected_grads.qkvb, L*3*C, "dqkvb");
            gradoks[6] = check_tensor(grads.attprojw, expected_grads.attprojw, L*C*C, "dattprojw");
            gradoks[7] = check_tensor(grads.attprojb, expected_grads.attprojb, L*C, "dattprojb");
            gradoks[8] = check_tensor(grads.ln2w, expected_grads.ln2w, L*C, "dln2w");
            gradoks[9] = check_tensor(grads.ln2b, expected_grads.ln2b, L*C, "dln2b");
            gradoks[10] = check_tensor(grads.fcw, expected_grads.fcw, L*4*C*C, "dfcw");
            gradoks[11] = check_tensor(grads.fcb, expected_grads.fcb, L*4*C, "dfcb");
            gradoks[12] = check_tensor(grads.fcprojw, expected_grads.fcprojw, L*C*4*C, "dfcprojw");
            gradoks[13] = check_tensor(grads.fcprojb, expected_grads.fcprojb, L*C, "dfcprojb");
            gradoks[14] = check_tensor(grads.lnfw, expected_grads.lnfw, C, "dlnfw");
            gradoks[15] = check_tensor(grads.lnfb, expected_grads.lnfb, C, "dlnfb");
            for (int i = 0; i < 16; i++) {
                allok = allok && gradoks[i];
            }
        }

        gpt2_update(&model, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.01f, step+1);

        // compare the losses
        float expected_loss = expected_losses[step];
        float actual_loss = model.mean_loss;
        int step_loss_ok = fabsf(expected_loss - actual_loss) < 1e-2;
        allok = allok && step_loss_ok;

        // print the timing information at the end
        printf("step %d: loss %f (took %f ms) OK = %d\n", step, model.mean_loss, time_elapsed_s * 1000, step_loss_ok);
    }

    // final judgement
    printf("overall okay: %d\n", allok);

    // free everything
    free(x);
    free(y);
    free(expected_logits);
    free(expected_loss);
    free(expected_grads_memory);
    gpt2_free(&model);
    return 0;
}
