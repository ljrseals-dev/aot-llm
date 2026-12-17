#pragma once
#include "aot/gguf.hpp"
#include <string>
#include <vector>

namespace aot {

struct ModelSpec {
  std::string arch;          // "llama", "qwen2", "phi3", "gemma3", ...
  uint32_t dim = 0;
  uint32_t hidden_dim = 0;
  uint32_t n_layers = 0;
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t vocab_size = 0;
  uint32_t context_length = 0;
  float rope_theta = 10000.f;
  std::vector<std::string> tensor_names;
};

ModelSpec extract_spec(const GGUF& g);

} // namespace aot
