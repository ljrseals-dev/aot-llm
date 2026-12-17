#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>

namespace aot {

// Quantized block layouts matching ggml
struct BlockQ4_0 {
  static constexpr int QK = 32;
  uint16_t d;          // fp16 scale
  uint8_t  qs[16];     // packed 4-bit values
};

struct BlockQ8_0 {
  static constexpr int QK = 32;
  uint16_t d;
  int8_t   qs[32];
};

struct BlockQ4_K {
  static constexpr int QK = 256;
  uint8_t  d[2];       // scales (fp16)
  uint8_t  dmin[2];
  uint8_t  scales[12];
  uint8_t  qs[128];
};

struct BlockQ6_K {
  static constexpr int QK = 256;
  uint8_t  ql[128];
  uint8_t  qh[64];
  int8_t   scales[16];
  uint16_t d;
};

inline float fp16_to_f32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp  = (h & 0x7C00u) >> 10;
  uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return sign ? -0.0f : 0.0f;
    float v = std::ldexp(static_cast<float>(mant), -24);
    return sign ? -v : v;
  }
  if (exp == 0x1F) {
    uint32_t bits = sign | 0x7F800000u | (mant ? 0x400000u : 0);
    float f; std::memcpy(&f, &bits, 4); return f;
  }
  exp += (127 - 15);
  uint32_t bits = sign | (exp << 23) | (mant << 13);
  float f; std::memcpy(&f, &bits, 4); return f;
}

// Scalar reference implementations
float vec_dot_q4_0(const BlockQ4_0* blk, const float* x);
float vec_dot_q8_0(const BlockQ8_0* blk, const float* x);

// Matrix-vector: y[n_rows] = W[n_rows, n_cols] * x[n_cols]
// W is stored row-major in quantized blocks
void matvec_q4_0(const void* weights, const float* x, float* y, int n_rows, int n_cols);
void matvec_q8_0(const void* weights, const float* x, float* y, int n_rows, int n_cols);

// Dispatch by ggml type
using MatvecFn = void(*)(const void* weights, const float* x, float* y, int n_rows, int n_cols);
MatvecFn select_matvec(uint32_t ggml_type);

// Common ops used by generated runtime
void rms_norm(float* out, const float* x, const float* weight, int n, float eps = 1e-5f);
void silu(float* x, int n);
void rope(float* q, float* k, int n_heads, int head_dim, int pos, float theta = 10000.f);

std::string kernel_backend_name();

} // namespace aot

// Q4_K / Q6_K scalar reference (oracle + integer path)
void  dequantize_row_q4_K(const void * src, float * y, int k);
void  dequantize_row_q6_K(const void * src, float * y, int k);
float dot_q4_K_q8_K       (const void * w, const void * a, int n_blocks);
float dot_q6_K_q8_K       (const void * w, const void * a, int n_blocks);
void  quantize_row_q8_K   (const float * x, void * out, int k);

enum class QType { Q4_0, Q4_K, Q6_K, Q8_0, F32 };
void matvec_qt(QType t, const void * w, const float * x, float * y, int rows, int cols);
