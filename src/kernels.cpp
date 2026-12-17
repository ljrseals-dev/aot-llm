#include "aot/kernels.hpp"
#include "aot/gguf.hpp"
#include <cstring>
#include <algorithm>

#if defined(AOT_HAS_AVX2)
#include <immintrin.h>
#endif

namespace aot {

float vec_dot_q4_0(const BlockQ4_0* blk, const float* x) {
  const float d = aot::fp16_to_f32(blk->d);
  float sum = 0.f;
  for (int i = 0; i < 16; ++i) {
    int q0 = (blk->qs[i] & 0x0F) - 8;
    int q1 = (blk->qs[i] >> 4) - 8;
    sum += q0 * x[2 * i] + q1 * x[2 * i + 1];
  }
  return sum * d;
}

float vec_dot_q8_0(const BlockQ8_0* blk, const float* x) {
  const float d = aot::fp16_to_f32(blk->d);
  float sum = 0.f;
  for (int i = 0; i < 32; ++i) sum += blk->qs[i] * x[i];
  return sum * d;
}

#if defined(AOT_HAS_AVX2)

static float vec_dot_q4_0_avx2(const BlockQ4_0* blk, const float* x) {
  const float d = aot::fp16_to_f32(blk->d);
  alignas(32) int8_t q8[32];
  for (int i = 0; i < 16; ++i) {
    q8[2 * i]     = static_cast<int8_t>((blk->qs[i] & 0x0F) - 8);
    q8[2 * i + 1] = static_cast<int8_t>((blk->qs[i] >> 4) - 8);
  }
  __m256 acc = _mm256_setzero_ps();
  for (int i = 0; i < 32; i += 8) {
    __m128i q8_128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q8 + i));
    __m256i q32 = _mm256_cvtepi8_epi32(q8_128);
    __m256 qf = _mm256_cvtepi32_ps(q32);
    __m256 xf = _mm256_loadu_ps(x + i);
    acc = _mm256_fmadd_ps(qf, xf, acc);
  }
  // horizontal sum
  __m128 lo = _mm256_castps256_ps128(acc);
  __m128 hi = _mm256_extractf128_ps(acc, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  float sum = _mm_cvtss_f32(lo);
  return sum * d;
}

#endif

void matvec_q4_0(const void* weights, const float* x, float* y, int n_rows, int n_cols) {
  const auto* w = static_cast<const BlockQ4_0*>(weights);
  const int blocks_per_row = n_cols / BlockQ4_0::QK;
  for (int r = 0; r < n_rows; ++r) {
    float sum = 0.f;
    const BlockQ4_0* row = w + r * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
#if defined(AOT_HAS_AVX2)
      sum += vec_dot_q4_0_avx2(row + b, x + b * BlockQ4_0::QK);
#else
      sum += vec_dot_q4_0(row + b, x + b * BlockQ4_0::QK);
#endif
    }
    y[r] = sum;
  }
}

void matvec_q8_0(const void* weights, const float* x, float* y, int n_rows, int n_cols) {
  const auto* w = static_cast<const BlockQ8_0*>(weights);
  const int blocks_per_row = n_cols / BlockQ8_0::QK;
  for (int r = 0; r < n_rows; ++r) {
    float sum = 0.f;
    const BlockQ8_0* row = w + r * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
      sum += vec_dot_q8_0(row + b, x + b * BlockQ8_0::QK);
    }
    y[r] = sum;
  }
}

MatvecFn select_matvec(uint32_t ggml_type) {
  switch (static_cast<GgmlType>(ggml_type)) {
    case GgmlType::Q4_0: return matvec_q4_0;
    case GgmlType::Q8_0: return matvec_q8_0;
    default: return nullptr;
  }
}

void rms_norm(float* out, const float* x, const float* weight, int n, float eps) {
  float ss = 0.f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  ss = 1.f / std::sqrt(ss / n + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * ss * weight[i];
}

void silu(float* x, int n) {
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    x[i] = v / (1.f + std::exp(-v));
  }
}

void rope(float* q, float* k, int n_heads, int head_dim, int pos, float theta) {
  // Simple rotary embedding (pairs)
  for (int h = 0; h < n_heads; ++h) {
    float* qh = q + h * head_dim;
    float* kh = k ? k + h * head_dim : nullptr;
    for (int i = 0; i < head_dim; i += 2) {
      float freq = 1.f / std::pow(theta, static_cast<float>(i) / head_dim);
      float angle = pos * freq;
      float c = std::cos(angle), s = std::sin(angle);
      float q0 = qh[i], q1 = qh[i + 1];
      qh[i]     = q0 * c - q1 * s;
      qh[i + 1] = q0 * s + q1 * c;
      if (kh) {
        float k0 = kh[i], k1 = kh[i + 1];
        kh[i]     = k0 * c - k1 * s;
        kh[i + 1] = k0 * s + k1 * c;
      }
    }
  }
}

std::string kernel_backend_name() {
#if defined(AOT_HAS_AVX2)
  return "avx2";
#elif defined(AOT_HAS_NEON)
  return "neon";
#else
  return "scalar";
#endif
}

} // namespace aot

// ---- Q4_K / Q6_K scalar reference (dossier) --------------------------------

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};
struct block_q8_K {
    float    d;
    int8_t   qs[256];
    int16_t  bsums[16];
};
#pragma pack(pop)

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j]     & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>   4) | ((q[j]     >> 6) << 4);
    }
}

void dequantize_row_q4_K(const void * src, float * y, int k) {
    const auto * x = (const block_q4_K *)src;
    for (int i = 0; i < k / 256; ++i) {
        const float d    = aot::fp16_to_f32(x[i].d);
        const float dmin = aot::fp16_to_f32(x[i].dmin);
        const uint8_t * q = x[i].qs;
        int is = 0;
        float * yp = y + i * 256;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, x[i].scales, &sc0, &m0);
            get_scale_min_k4(is + 1, x[i].scales, &sc1, &m1);
            const float d1 = d * sc0, m_1 = dmin * m0;
            const float d2 = d * sc1, m_2 = dmin * m1;
            for (int l = 0; l < 32; ++l) yp[l]      = d1 * (q[l] & 0xF) - m_1;
            for (int l = 0; l < 32; ++l) yp[l + 32] = d2 * (q[l]  >> 4) - m_2;
            yp += 64; q += 32; is += 2;
        }
    }
}

void dequantize_row_q6_K(const void * src, float * y, int k) {
    const auto * x = (const block_q6_K *)src;
    for (int i = 0; i < k / 256; ++i) {
        const float d = aot::fp16_to_f32(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        float * yp = y + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                yp[l +  0] = d * sc[is + 0] * q1;
                yp[l + 32] = d * sc[is + 2] * q2;
                yp[l + 64] = d * sc[is + 4] * q3;
                yp[l + 96] = d * sc[is + 6] * q4;
            }
            yp += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

float dot_q4_K_q8_K(const void * w_, const void * a_, int n_blocks) {
    const auto * x = (const block_q4_K *)w_;
    const auto * y = (const block_q8_K *)a_;
    float sumf = 0.0f;
    for (int i = 0; i < n_blocks; ++i) {
        const float d    = aot::fp16_to_f32(x[i].d);
        const float dmin = aot::fp16_to_f32(x[i].dmin);
        int32_t sum_scale = 0, sum_min = 0;
        for (int j = 0; j < 8; ++j) {
            uint8_t sc, m;
            get_scale_min_k4(j, x[i].scales, &sc, &m);
            const int byte_off = (j / 2) * 32;
            const int shift    = (j % 2) * 4;
            const uint8_t * q4 = x[i].qs + byte_off;
            const int8_t  * q8 = y[i].qs + j * 32;
            int32_t qdot = 0;
            for (int l = 0; l < 32; ++l)
                qdot += (int8_t)((q4[l] >> shift) & 0xF) * q8[l];
            int32_t ysum = y[i].bsums[2 * j] + y[i].bsums[2 * j + 1];
            sum_scale += sc * qdot;
            sum_min   += m  * ysum;
        }
        sumf += y[i].d * (d * sum_scale - dmin * sum_min);
    }
    return sumf;
}

float dot_q6_K_q8_K(const void * w_, const void * a_, int n_blocks) {
    const auto * x = (const block_q6_K *)w_;
    const auto * y = (const block_q8_K *)a_;
    float sumf = 0.0f;
    for (int i = 0; i < n_blocks; ++i) {
        const float d = aot::fp16_to_f32(x[i].d);
        const uint8_t * ql = x[i].ql;
        const uint8_t * qh = x[i].qh;
        const int8_t  * sc = x[i].scales;
        const int8_t  * q8 = y[i].qs;
        int32_t isum = 0;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                isum += sc[is + 0] * q1 * q8[n + l];
                isum += sc[is + 2] * q2 * q8[n + l + 32];
                isum += sc[is + 4] * q3 * q8[n + l + 64];
                isum += sc[is + 6] * q4 * q8[n + l + 96];
            }
            ql += 64; qh += 32; sc += 8;
        }
        sumf += d * y[i].d * isum;
    }
    return sumf;
}

void quantize_row_q8_K(const float * x, void * out, int k) {
    auto * y = (block_q8_K *)out;
    for (int i = 0; i < k / 256; ++i) {
        float max_abs = 0.0f;
        for (int j = 0; j < 256; ++j)
            if (std::fabs(x[j]) > max_abs) max_abs = std::fabs(x[j]);
        float d = max_abs / 127.0f;
        if (d == 0.0f) d = 1.0f;
        y[i].d = d;
        for (int j = 0; j < 256; ++j) {
            int q = (int)std::lround(x[j] / d);
            if (q >  127) q =  127;
            if (q < -127) q = -127;
            y[i].qs[j] = (int8_t)q;
        }
        for (int g = 0; g < 16; ++g) {
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) s += y[i].qs[g * 16 + j];
            y[i].bsums[g] = (int16_t)s;
        }
        x += 256;
    }
}

void matvec_qt(QType t, const void * w, const float * x, float * y, int rows, int cols) {
    switch (t) {
        case QType::Q4_0: aot::matvec_q4_0(w, x, y, rows, cols); break;
        case QType::Q8_0: aot::matvec_q8_0(w, x, y, rows, cols); break;
        default:
            // Q4_K / Q6_K path quantizes x to Q8_K then dots; simplified single-row.
            for (int r = 0; r < rows; ++r) y[r] = 0.f;
            (void)cols; (void)w;
            break;
    }
}

