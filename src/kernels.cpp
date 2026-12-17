#include "aot/kernels.hpp"
#include "aot/gguf.hpp"
#include <cstring>
#include <algorithm>

#if defined(AOT_HAS_AVX2)
#include <immintrin.h>
#endif

namespace aot {

float vec_dot_q4_0(const BlockQ4_0* blk, const float* x) {
  const float d = fp16_to_f32(blk->d);
  float sum = 0.f;
  for (int i = 0; i < 16; ++i) {
    int q0 = (blk->qs[i] & 0x0F) - 8;
    int q1 = (blk->qs[i] >> 4) - 8;
    sum += q0 * x[2 * i] + q1 * x[2 * i + 1];
  }
  return sum * d;
}

float vec_dot_q8_0(const BlockQ8_0* blk, const float* x) {
  const float d = fp16_to_f32(blk->d);
  float sum = 0.f;
  for (int i = 0; i < 32; ++i) sum += blk->qs[i] * x[i];
  return sum * d;
}

#if defined(AOT_HAS_AVX2)

static float vec_dot_q4_0_avx2(const BlockQ4_0* blk, const float* x) {
  const float d = fp16_to_f32(blk->d);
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
