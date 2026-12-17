#pragma once
#include "aot/gguf.hpp"
#include <string>
#include <vector>
#include <unordered_map>

namespace aot {

// Minimal tokenizer that reads the SPM / BPE vocab from GGUF metadata when present.
// Full SentencePiece decoding is not reimplemented here; this provides the interface
// and a simple byte-level fallback for testing the pipeline.
class Tokenizer {
public:
  explicit Tokenizer(const GGUF& g);

  std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const;
  std::string decode(const std::vector<int32_t>& ids) const;
  std::string decode_token(int32_t id) const;

  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t pad_id() const { return pad_id_; }
  size_t vocab_size() const { return vocab_.size(); }

private:
  std::vector<std::string> vocab_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  int32_t bos_id_ = 1;
  int32_t eos_id_ = 2;
  int32_t pad_id_ = -1;
  std::string model_type_; // "llama", "gpt2", ...
};

} // namespace aot
