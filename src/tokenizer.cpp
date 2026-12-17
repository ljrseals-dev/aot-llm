#include "aot/tokenizer.hpp"
#include <sstream>

namespace aot {

Tokenizer::Tokenizer(const GGUF& g) {
  model_type_ = g.get_string("tokenizer.ggml.model", "unknown");
  bos_id_ = static_cast<int32_t>(g.get_u32("tokenizer.ggml.bos_token_id", 1));
  eos_id_ = static_cast<int32_t>(g.get_u32("tokenizer.ggml.eos_token_id", 2));
  pad_id_ = static_cast<int32_t>(g.get_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(-1)));

  // Real GGUF stores tokens as an ARRAY of STRING. Full extraction requires
  // walking the array type; for the skeleton we keep a minimal vocab so that
  // the rest of the pipeline can compile and be tested.
  // Production code should parse the full array into vocab_ / token_to_id_.
  vocab_.resize(256);
  for (int i = 0; i < 256; ++i) {
    vocab_[i] = std::string(1, static_cast<char>(i));
    token_to_id_[vocab_[i]] = i;
  }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
  std::vector<int32_t> ids;
  if (add_bos) ids.push_back(bos_id_);
  // Byte-level fallback
  for (unsigned char c : text) {
    ids.push_back(static_cast<int32_t>(c));
  }
  return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (auto id : ids) out += decode_token(id);
  return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
  if (id >= 0 && static_cast<size_t>(id) < vocab_.size()) return vocab_[id];
  return "";
}

} // namespace aot
