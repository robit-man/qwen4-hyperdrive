#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "repack.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#define WIDTH 2048
#define ROWS 1024
#define BLOCKS (WIDTH / QK_K)
static block_q4_Kx8 weights[ROWS / 8][BLOCKS];
static block_q8_K act[2][BLOCKS];
static float values[WIDTH], out[2][ROWS], reference[2][ROWS];
static uint32_t state = 17;
static uint32_t random_bits() {
    state = state * 1664525u + 1013904223u;
    return state;
}
int main() {
    auto *ctx = ggml_init({1024 * 1024, nullptr, false});
    if (!ctx)
        return 2;
    ggml_cpu_init();
    for (auto &row : weights)
        for (auto &b : row) {
            for (int i = 0; i < 8; ++i) {
                b.d[i] = ggml_fp32_to_fp16((random_bits() % 100 + 1) * 0.00001f);
                b.dmin[i] = ggml_fp32_to_fp16((random_bits() % 100 + 1) * 0.00001f);
            }
            for (auto &v : b.scales)
                v = random_bits() >> 24;
            for (auto &v : b.qs)
                v = random_bits() >> 24;
        }
    for (int i = 0; i < 2; ++i) {
        for (auto &v : values)
            v = int32_t(random_bits()) / 2147483648.0f;
        quantize_row_q8_K_ref(values, act[i], WIDTH);
        ggml_gemv_q4_K_8x8_q8_K(WIDTH, reference[i], ROWS, weights, act[i], 1, ROWS);
    }
    ggml_gemv_q4_K_8x8_pair(WIDTH, out[0], out[1], weights, act[0], act[1], ROWS);
    int bad = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < ROWS; ++j)
            bad += memcmp(&out[i][j], &reference[i][j], 4) != 0;
    printf("bit_mismatches=%d total=%d checksum=%f\n", bad, 2 * ROWS,
           out[0][ROWS - 1] + out[1][ROWS - 1]);
    if (bad)
        return 1;
    for (int paired = 0; paired < 2; ++paired) {
        auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 500; ++rep) {
            if (paired)
                ggml_gemv_q4_K_8x8_pair(WIDTH, out[0], out[1], weights, act[0], act[1], ROWS);
            else
                for (int i = 0; i < 2; ++i)
                    ggml_gemv_q4_K_8x8_q8_K(WIDTH, out[i], ROWS, weights, act[i], 1, ROWS);
        }
        printf("paired=%d elapsed=%f checksum=%f\n", paired,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
               out[0][ROWS - 1] + out[1][ROWS - 1]);
    }
    ggml_free(ctx);
}
