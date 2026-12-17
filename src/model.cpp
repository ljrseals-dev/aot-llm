#include "aot/model.hpp"

namespace aot {

ModelSpec extract_spec(const GGUF& g) {
  ModelSpec s;
  s.arch = g.architecture();
  s.dim = g.n_embd();
  s.hidden_dim = g.n_ff();
  s.n_layers = g.n_layer();
  s.n_heads = g.n_head();
  s.n_kv_heads = g.n_head_kv();
  s.context_length = g.get_u32(s.arch + ".context_length", 2048);
  s.rope_theta = g.get_f32(s.arch + ".rope.freq_base", 10000.f);

  // vocab from tokenizer.ggml.tokens if present (array length is not stored as u32;
  // many GGUFs put tokenizer.ggml.model = "llama" and n_vocab elsewhere)
  s.vocab_size = g.get_u32("tokenizer.ggml.tokens", 0);
  if (s.vocab_size == 0) {
    // fallback common keys
    s.vocab_size = g.get_u32(s.arch + ".vocab_size", 32000);
  }

  for (const auto& t : g.tensors()) s.tensor_names.push_back(t.name);
  return s;
}

} // namespace aot
