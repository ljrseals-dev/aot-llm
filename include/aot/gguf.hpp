#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <memory>

namespace aot {

enum class GGUFType : uint32_t {
  UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3,
  UINT32 = 4, INT32 = 5, FLOAT32 = 6, BOOL = 7,
  STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12
};

// GGML tensor types used by aot-llm (subset)
enum class GgmlType : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3,
  Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
  IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19,
  IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
  I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29,
  BF16 = 30
};

struct GGUFHeader {
  uint32_t magic = 0;      // "GGUF"
  uint32_t version = 0;    // 2 or 3
  uint64_t tensor_count = 0;
  uint64_t kv_count = 0;
};

struct TensorDesc {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type = 0;
  uint64_t offset = 0;     // relative to data section
};

class GGUF {
public:
  explicit GGUF(const std::string& path);
  ~GGUF();

  GGUF(const GGUF&) = delete;
  GGUF& operator=(const GGUF&) = delete;
  GGUF(GGUF&&) noexcept;
  GGUF& operator=(GGUF&&) noexcept;

  const GGUFHeader& header() const { return hdr_; }
  const std::vector<TensorDesc>& tensors() const { return tensors_; }
  const uint8_t* base() const { return static_cast<const uint8_t*>(base_); }
  size_t size() const { return size_; }
  size_t data_offset() const { return data_offset_; }

  const uint8_t* tensor_data(const TensorDesc& t) const {
    return static_cast<const uint8_t*>(base_) + data_offset_ + t.offset;
  }

  // Convenience metadata accessors
  std::string get_string(const std::string& key, const std::string& def = "") const;
  uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
  uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
  float get_f32(const std::string& key, float def = 0.f) const;
  bool has_key(const std::string& key) const;
  bool get_bool(const std::string& key, bool def = false) const;

  // Array metadata accessors (GGUF_TYPE_ARRAY)
  std::vector<std::string> get_string_array(const std::string& key) const;
  std::vector<float>       get_f32_array(const std::string& key) const;
  std::vector<int32_t>     get_i32_array(const std::string& key) const;

  // Architecture helpers
  std::string architecture() const;
  uint32_t n_embd() const;
  uint32_t n_layer() const;
  uint32_t n_head() const;
  uint32_t n_head_kv() const;
  uint32_t n_ff() const;
  uint32_t n_vocab() const;

private:
  int fd_ = -1;
  void* base_ = nullptr;   // MAP_FAILED on error, but we throw
  size_t size_ = 0;
  size_t data_offset_ = 0;
  GGUFHeader hdr_{};
  std::vector<TensorDesc> tensors_;
  std::unordered_map<std::string, std::vector<uint8_t>> kv_raw_; // key -> raw value bytes (type-prefixed)

  void parse();
  const uint8_t* read_string(const uint8_t* p, const uint8_t* end, std::string& out);
  const uint8_t* skip_value(const uint8_t* p, const uint8_t* end, GGUFType type);
  const uint8_t* read_value(const uint8_t* p, const uint8_t* end, GGUFType type, std::vector<uint8_t>& out);
};

// Byte size of one element / block for a ggml type
size_t ggml_type_size(uint32_t type);
size_t ggml_blck_size(uint32_t type);
size_t tensor_nbytes(const TensorDesc& t);

} // namespace aot
