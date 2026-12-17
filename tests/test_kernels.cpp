#include "aot/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace aot;

static bool close(float a, float b, float eps) {
    return std::fabs(a - b) <= eps * (1.0f + std::fabs(b));
}

#pragma pack(push, 1)
struct B4K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct B6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct B8K { float d; int8_t qs[256]; int16_t bsums[16]; };
#pragma pack(pop)

static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint16_t s = (uint16_t)((x >> 16) & 0x8000);
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (e <= 0)  return s;
    if (e >= 31) return s | 0x7C00;
    return s | (uint16_t)(e << 10) | (uint16_t)(m >> 13);
}

int main() {
    std::mt19937 rng(1);
    B4K w4{};
    w4.d = f2h(0.5f); w4.dmin = f2h(-0.2f);
    for (int i = 0; i < 12; ++i) w4.scales[i] = rng() & 0xFF;
    for (int i = 0; i < 128; ++i) w4.qs[i] = rng() & 0xFF;
    float wf[256];
    dequantize_row_q4_K(&w4, wf, 256);
    B8K a{}; a.d = 0.1f;
    for (int i = 0; i < 256; ++i) a.qs[i] = (int8_t)((int)(rng() % 254) - 127);
    for (int g = 0; g < 16; ++g) {
        int s = 0; for (int j = 0; j < 16; ++j) s += a.qs[g*16+j];
        a.bsums[g] = (int16_t)s;
    }
    float oracle = 0.f;
    for (int i = 0; i < 256; ++i) oracle += wf[i] * (a.qs[i] * a.d);
    float got = dot_q4_K_q8_K(&w4, &a, 1);
    if (!close(got, oracle, 1e-5f)) {
        fprintf(stderr, "FAIL q4_K: got %f oracle %f\n", got, oracle);
        return 1;
    }
    printf("PASS q4_K  got=%f oracle=%f\n", got, oracle);

    B6K w6{};
    for (int i = 0; i < 128; ++i) w6.ql[i] = rng() & 0xFF;
    for (int i = 0; i < 64; ++i) w6.qh[i] = rng() & 0xFF;
    for (int i = 0; i < 16; ++i) w6.scales[i] = (int8_t)(rng() & 0xFF);
    w6.d = f2h(0.25f);
    dequantize_row_q6_K(&w6, wf, 256);
    oracle = 0.f;
    for (int i = 0; i < 256; ++i) oracle += wf[i] * (a.qs[i] * a.d);
    got = dot_q6_K_q8_K(&w6, &a, 1);
    if (!close(got, oracle, 1e-5f)) {
        fprintf(stderr, "FAIL q6_K: got %f oracle %f\n", got, oracle);
        return 1;
    }
    printf("PASS q6_K  got=%f oracle=%f\n", got, oracle);
    return 0;
}
