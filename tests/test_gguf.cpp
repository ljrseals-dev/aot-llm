#include "aot/gguf.hpp"
#include "aot/kernels.hpp"
#include <iostream>
#include <cmath>
#include <cassert>

int main() {
  // Unit-test kernels without a GGUF file
  aot::BlockQ4_0 blk{};
  blk.d = 0x3C00; // fp16 1.0
  for (int i = 0; i < 16; ++i) blk.qs[i] = 0x88; // 8 and 8 → 0 after -8

  float x[32];
  for (int i = 0; i < 32; ++i) x[i] = 1.f;
  float d = aot::vec_dot_q4_0(&blk, x);
  // all zeros → sum 0
  if (std::fabs(d) > 1e-5f) {
    std::cerr << "unexpected dot product: " << d << "\n";
    return 1;
  }

  std::cout << "kernel backend: " << aot::kernel_backend_name() << "\n";
  std::cout << "test_gguf: ok\n";
  return 0;
}
