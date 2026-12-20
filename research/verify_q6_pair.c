#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "quants.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define WIDTH 2048
#define ROWS 1024
#define BLOCKS (WIDTH / QK_K)
static float values[WIDTH];
static block_q6_K weights[ROWS][BLOCKS];
static block_q8_K act[2][BLOCKS];
static float results[ROWS][2];
static uint32_t state = 17;
static void random_values(void) {
    for (int i = 0; i < WIDTH; ++i) {
        state = state * 1664525u + 1013904223u;
        values[i] = (int32_t)state / 2147483648.0f;
    }
}
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}
int main(void) {
    struct ggml_context *ctx = ggml_init(
        (struct ggml_init_params){.mem_size = 1024 * 1024, .mem_buffer = NULL, .no_alloc = false});
    if (!ctx)
        return 2;
    ggml_cpu_init();
    ggml_time_init();
    for (int r = 0; r < ROWS; ++r) {
        random_values();
        quantize_row_q6_K_ref(values, weights[r], WIDTH);
    }
    for (int j = 0; j < 2; ++j) {
        random_values();
        quantize_row_q8_K_ref(values, act[j], WIDTH);
    }
    int bad = 0;
    for (int r = 0; r < ROWS; ++r) {
        float a, b, c, d;
        ggml_vec_dot_q6_K_q8_K(WIDTH, &a, 0, weights[r], 0, act[0], 0, 1);
        ggml_vec_dot_q6_K_q8_K(WIDTH, &b, 0, weights[r], 0, act[1], 0, 1);
        ggml_vec_dot_q6_K_q8_K_pair(WIDTH, &c, &d, weights[r], act[0], act[1]);
        bad += memcmp(&a, &c, 4) != 0;
        bad += memcmp(&b, &d, 4) != 0;
    }
    printf("bit_mismatches=%d total=%d\n", bad, ROWS * 2);
    if (bad)
        return 1;
    for (int paired = 0; paired < 2; ++paired) {
        double start = seconds();
        for (int repeat = 0; repeat < 500; ++repeat)
            for (int r = 0; r < ROWS; ++r) {
                if (paired)
                    ggml_vec_dot_q6_K_q8_K_pair(WIDTH, &results[r][0], &results[r][1], weights[r],
                                                act[0], act[1]);
                else {
                    ggml_vec_dot_q6_K_q8_K(WIDTH, &results[r][0], 0, weights[r], 0, act[0], 0, 1);
                    ggml_vec_dot_q6_K_q8_K(WIDTH, &results[r][1], 0, weights[r], 0, act[1], 0, 1);
                }
            }
        printf("paired=%d elapsed=%.6f checksum=%f\n", paired, seconds() - start,
               results[ROWS - 1][0] + results[ROWS - 1][1]);
    }
    return 0;
}
