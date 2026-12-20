#include "ggml-cpu.h"
#include "vec.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#define WIDTH 2048
#define ROWS 1024
static float weights[ROWS][WIDTH], act[2][WIDTH], out[ROWS][2];
static uint32_t state = 17;
static float value() {
    state = state * 1664525u + 1013904223u;
    return int32_t(state) / 2147483648.0f;
}
int main() {
    ggml_cpu_init();
    for (auto &r : weights)
        for (float &v : r)
            v = value();
    for (auto &r : act)
        for (float &v : r)
            v = value();
    int bad = 0;
    for (int i = 0; i < ROWS; ++i) {
        float a, b, c, d;
        ggml_vec_dot_f32(WIDTH, &a, 0, weights[i], 0, act[0], 0, 1);
        ggml_vec_dot_f32(WIDTH, &b, 0, weights[i], 0, act[1], 0, 1);
        ggml_vec_dot_f32_pair(WIDTH, &c, &d, weights[i], act[0], act[1]);
        bad += memcmp(&a, &c, 4) != 0;
        bad += memcmp(&b, &d, 4) != 0;
    }
    printf("bit_mismatches=%d total=%d\n", bad, 2 * ROWS);
    if (bad)
        return 1;
    for (int pair = 0; pair < 2; ++pair) {
        auto t = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 500; ++rep)
            for (int i = 0; i < ROWS; ++i) {
                if (pair)
                    ggml_vec_dot_f32_pair(WIDTH, &out[i][0], &out[i][1], weights[i], act[0],
                                          act[1]);
                else {
                    ggml_vec_dot_f32(WIDTH, &out[i][0], 0, weights[i], 0, act[0], 0, 1);
                    ggml_vec_dot_f32(WIDTH, &out[i][1], 0, weights[i], 0, act[1], 0, 1);
                }
            }
        printf("paired=%d elapsed=%f checksum=%f\n", pair,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(),
               out[ROWS - 1][0] + out[ROWS - 1][1]);
    }
}
