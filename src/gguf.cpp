#include "aot/gguf.hpp"
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <algorithm>

namespace aot {

namespace {

inline uint16_t read_u16(const uint8_t* p) {
  uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t read_u32(const uint8_t* p) {
  uint32_t v; std::memcpy(&v, p, 4); return v;
}
inline uint64_t read_u64(const uint8_t* p) {
  uint64_t v; std::memcpy(&v, p, 8); return v;
}
inline float read_f32(const uint8_t* p) {
  float v; std::memcpy(&v, p, 4); return v;
}

} // namespace

size_t ggml_type_size(uint32_t type) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::F32:  return 4;
    case GgmlType::F16:  return 2;
    case GgmlType::BF16: return 2;
    case GgmlType::Q4_0: return 18;   // 2 + 16
    case GgmlType::Q4_1: return 20;
    case GgmlType::Q5_0: return 22;
    case GgmlType::Q5_1: return 24;
    case GgmlType::Q8_0: return 34;   // 2 + 32
    case GgmlType::Q8_1: return 36;
    case GgmlType::Q2_K: return 84;
    case GgmlType::Q3_K: return 110;
    case GgmlType::Q4_K: return 144;
    case GgmlType::Q5_K: return 176;
    case GgmlType::Q6_K: return 210;
    case GgmlType::Q8_K: return 292;
    case GgmlType::I8:   return 1;
    case GgmlType::I16:  return 2;
    case GgmlType::I32:  return 4;
    case GgmlType::I64:  return 8;
    case GgmlType::F64:  return 8;
    default: return 0;
  }
}

size_t ggml_blck_size(uint32_t type) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::Q4_0: case GgmlType::Q4_1:
    case GgmlType::Q5_0: case GgmlType::Q5_1:
    case GgmlType::Q8_0: case GgmlType::Q8_1:
      return 32;
    case GgmlType::Q2_K: case GgmlType::Q3_K:
    case GgmlType::Q4_K: case GgmlType::Q5_K:
    case GgmlType::Q6_K: case GgmlType::Q8_K:
      return 256;
    default:
      return 1;
  }
}

size_t tensor_nbytes(const TensorDesc& t) {
  if (t.dims.empty()) return 0;
  size_t ne = 1;
  for (auto d : t.dims) ne *= static_cast<size_t>(d);
  size_t bs = ggml_blck_size(t.ggml_type);
  size_t ts = ggml_type_size(t.ggml_type);
  if (bs == 0 || ts == 0) return 0;
  // For block-quantized types, ne must be multiple of block size
  return (ne / bs) * ts;
}

GGUF::GGUF(const std::string& path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("GGUF: open failed: " + path);
  struct stat st{};
  if (::fstat(fd_, &st) != 0) {
    ::close(fd_);
    throw std::runtime_error("GGUF: fstat failed");
  }
  size_ = static_cast<size_t>(st.st_size);
  if (size_ < 24) {
    ::close(fd_);
    throw std::runtime_error("GGUF: file too small");
  }
  base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (base_ == MAP_FAILED) {
    ::close(fd_);
    throw std::runtime_error("GGUF: mmap failed");
  }
  parse();
}

GGUF::~GGUF() {
  if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
  if (fd_ >= 0) ::close(fd_);
}

GGUF::GGUF(GGUF&& o) noexcept
  : fd_(o.fd_), base_(o.base_), size_(o.size_), data_offset_(o.data_offset_),
    hdr_(o.hdr_), tensors_(std::move(o.tensors_)), kv_raw_(std::move(o.kv_raw_)) {
  o.fd_ = -1;
  o.base_ = nullptr;
  o.size_ = 0;
}

GGUF& GGUF::operator=(GGUF&& o) noexcept {
  if (this != &o) {
    if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
    if (fd_ >= 0) ::close(fd_);
    fd_ = o.fd_; base_ = o.base_; size_ = o.size_; data_offset_ = o.data_offset_;
    hdr_ = o.hdr_; tensors_ = std::move(o.tensors_); kv_raw_ = std::move(o.kv_raw_);
    o.fd_ = -1; o.base_ = nullptr; o.size_ = 0;
  }
  return *this;
}

const uint8_t* GGUF::read_string(const uint8_t* p, const uint8_t* end, std::string& out) {
  if (p + 8 > end) throw std::runtime_error("GGUF: truncated string length");
  uint64_t len = read_u64(p); p += 8;
  if (p + len > end) throw std::runtime_error("GGUF: truncated string data");
  out.assign(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
  return p + len;
}

const uint8_t* GGUF::skip_value(const uint8_t* p, const uint8_t* end, GGUFType type) {
  switch (type) {
    case GGUFType::UINT8: case GGUFType::INT8: case GGUFType::BOOL:
      return p + 1;
    case GGUFType::UINT16: case GGUFType::INT16:
      return p + 2;
    case GGUFType::UINT32: case GGUFType::INT32: case GGUFType::FLOAT32:
      return p + 4;
    case GGUFType::UINT64: case GGUFType::INT64: case GGUFType::FLOAT64:
      return p + 8;
    case GGUFType::STRING: {
      if (p + 8 > end) throw std::runtime_error("GGUF: truncated string");
      uint64_t len = read_u64(p);
      return p + 8 + len;
    }
    case GGUFType::ARRAY: {
      if (p + 4 + 8 > end) throw std::runtime_error("GGUF: truncated array");
      GGUFType et = static_cast<GGUFType>(read_u32(p)); p += 4;
      uint64_t n = read_u64(p); p += 8;
      for (uint64_t i = 0; i < n; ++i) p = skip_value(p, end, et);
      return p;
    }
    default:
      throw std::runtime_error("GGUF: unknown value type");
  }
}

const uint8_t* GGUF::read_value(const uint8_t* p, const uint8_t* end, GGUFType type, std::vector<uint8_t>& out) {
  const uint8_t* start = p;
  p = skip_value(p, end, type);
  out.assign(start, p);
  return p;
}

void GGUF::parse() {
  const uint8_t* p = static_cast<const uint8_t*>(base_);
  const uint8_t* end = p + size_;

  if (std::memcmp(p, "GGUF", 4) != 0)
    throw std::runtime_error("GGUF: bad magic");
  hdr_.magic = read_u32(p); p += 4;
  hdr_.version = read_u32(p); p += 4;
  if (hdr_.version != 2 && hdr_.version != 3)
    throw std::runtime_error("GGUF: unsupported version " + std::to_string(hdr_.version));
  hdr_.tensor_count = read_u64(p); p += 8;
  hdr_.kv_count = read_u64(p); p += 8;

  // KV pairs
  for (uint64_t i = 0; i < hdr_.kv_count; ++i) {
    std::string key;
    p = read_string(p, end, key);
    if (p + 4 > end) throw std::runtime_error("GGUF: truncated KV type");
    GGUFType vt = static_cast<GGUFType>(read_u32(p)); p += 4;
    std::vector<uint8_t> val;
    p = read_value(p, end, vt, val);
    // Store type + value
    std::vector<uint8_t> stored;
    uint32_t t = static_cast<uint32_t>(vt);
    stored.resize(4 + val.size());
    std::memcpy(stored.data(), &t, 4);
    std::memcpy(stored.data() + 4, val.data(), val.size());
    kv_raw_[std::move(key)] = std::move(stored);
  }

  // Tensor infos
  tensors_.reserve(static_cast<size_t>(hdr_.tensor_count));
  for (uint64_t i = 0; i < hdr_.tensor_count; ++i) {
    TensorDesc td;
    p = read_string(p, end, td.name);
    if (p + 4 > end) throw std::runtime_error("GGUF: truncated n_dims");
    uint32_t n_dims = read_u32(p); p += 4;
    td.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      if (p + 8 > end) throw std::runtime_error("GGUF: truncated dim");
      td.dims[d] = read_u64(p); p += 8;
    }
    if (p + 4 + 8 > end) throw std::runtime_error("GGUF: truncated type/offset");
    td.ggml_type = read_u32(p); p += 4;
    td.offset = read_u64(p); p += 8;
    tensors_.push_back(std::move(td));
  }

  // Align to 32 bytes for data section (GGUF convention)
  size_t off = static_cast<size_t>(p - static_cast<const uint8_t*>(base_));
  data_offset_ = (off + 31) & ~size_t(31);
  if (data_offset_ > size_) throw std::runtime_error("GGUF: data section past EOF");
}

bool GGUF::has_key(const std::string& key) const {
  return kv_raw_.count(key) > 0;
}

std::string GGUF::get_string(const std::string& key, const std::string& def) const {
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return def;
  const auto& raw = it->second;
  if (raw.size() < 4) return def;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) != GGUFType::STRING) return def;
  if (raw.size() < 12) return def;
  uint64_t len = read_u64(raw.data() + 4);
  if (12 + len > raw.size()) return def;
  return std::string(reinterpret_cast<const char*>(raw.data() + 12), static_cast<size_t>(len));
}

uint32_t GGUF::get_u32(const std::string& key, uint32_t def) const {
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return def;
  const auto& raw = it->second;
  if (raw.size() < 8) return def;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) == GGUFType::UINT32)
    return read_u32(raw.data() + 4);
  if (static_cast<GGUFType>(t) == GGUFType::INT32)
    return static_cast<uint32_t>(read_u32(raw.data() + 4));
  return def;
}

uint64_t GGUF::get_u64(const std::string& key, uint64_t def) const {
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return def;
  const auto& raw = it->second;
  if (raw.size() < 12) return def;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) == GGUFType::UINT64)
    return read_u64(raw.data() + 4);
  if (static_cast<GGUFType>(t) == GGUFType::UINT32)
    return read_u32(raw.data() + 4);
  return def;
}

float GGUF::get_f32(const std::string& key, float def) const {
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return def;
  const auto& raw = it->second;
  if (raw.size() < 8) return def;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) == GGUFType::FLOAT32)
    return read_f32(raw.data() + 4);
  return def;
}


bool GGUF::get_bool(const std::string& key, bool def) const {
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return def;
  const auto& raw = it->second;
  if (raw.size() < 5) return def;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) != GGUFType::BOOL) return def;
  return raw[4] != 0;
}

std::vector<std::string> GGUF::get_string_array(const std::string& key) const {
  std::vector<std::string> out;
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return out;
  const auto& raw = it->second;
  if (raw.size() < 4 + 4 + 8) return out;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) != GGUFType::ARRAY) return out;
  const uint8_t* p = raw.data() + 4;
  uint32_t et = read_u32(p); p += 4;
  if (static_cast<GGUFType>(et) != GGUFType::STRING) return out;
  uint64_t n = read_u64(p); p += 8;
  const uint8_t* end = raw.data() + raw.size();
  out.reserve(static_cast<size_t>(n));
  for (uint64_t i = 0; i < n; ++i) {
    if (p + 8 > end) break;
    uint64_t len = read_u64(p); p += 8;
    if (p + len > end) break;
    out.emplace_back(reinterpret_cast<const char*>(p), static_cast<size_t>(len));
    p += len;
  }
  return out;
}

std::vector<float> GGUF::get_f32_array(const std::string& key) const {
  std::vector<float> out;
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return out;
  const auto& raw = it->second;
  if (raw.size() < 4 + 4 + 8) return out;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) != GGUFType::ARRAY) return out;
  const uint8_t* p = raw.data() + 4;
  uint32_t et = read_u32(p); p += 4;
  if (static_cast<GGUFType>(et) != GGUFType::FLOAT32) return out;
  uint64_t n = read_u64(p); p += 8;
  const uint8_t* end = raw.data() + raw.size();
  out.reserve(static_cast<size_t>(n));
  for (uint64_t i = 0; i < n && p + 4 <= end; ++i) {
    out.push_back(read_f32(p)); p += 4;
  }
  return out;
}

std::vector<int32_t> GGUF::get_i32_array(const std::string& key) const {
  std::vector<int32_t> out;
  auto it = kv_raw_.find(key);
  if (it == kv_raw_.end()) return out;
  const auto& raw = it->second;
  if (raw.size() < 4 + 4 + 8) return out;
  uint32_t t = read_u32(raw.data());
  if (static_cast<GGUFType>(t) != GGUFType::ARRAY) return out;
  const uint8_t* p = raw.data() + 4;
  uint32_t et = read_u32(p); p += 4;
  uint64_t n = read_u64(p); p += 8;
  const uint8_t* end = raw.data() + raw.size();
  out.reserve(static_cast<size_t>(n));
  auto ety = static_cast<GGUFType>(et);
  if (ety == GGUFType::INT32 || ety == GGUFType::UINT32) {
    for (uint64_t i = 0; i < n && p + 4 <= end; ++i) {
      out.push_back(static_cast<int32_t>(read_u32(p))); p += 4;
    }
  } else if (ety == GGUFType::INT8 || ety == GGUFType::UINT8) {
    for (uint64_t i = 0; i < n && p + 1 <= end; ++i) {
      out.push_back(static_cast<int32_t>(*p++)); 
    }
  }
  return out;
}


std::string GGUF::architecture() const {
  return get_string("general.architecture", "unknown");
}

uint32_t GGUF::n_embd() const {
  auto arch = architecture();
  return get_u32(arch + ".embedding_length", get_u32(arch + ".n_embd", 0));
}

uint32_t GGUF::n_layer() const {
  auto arch = architecture();
  return get_u32(arch + ".block_count", get_u32(arch + ".n_layer", 0));
}

uint32_t GGUF::n_head() const {
  auto arch = architecture();
  return get_u32(arch + ".attention.head_count", get_u32(arch + ".n_head", 0));
}

uint32_t GGUF::n_head_kv() const {
  auto arch = architecture();
  return get_u32(arch + ".attention.head_count_kv", get_u32(arch + ".n_head_kv", n_head()));
}

uint32_t GGUF::n_ff() const {
  auto arch = architecture();
  return get_u32(arch + ".feed_forward_length", get_u32(arch + ".n_ff", 0));
}

uint32_t GGUF::n_vocab() const {
  // Prefer tokenizer.ggml.tokens array length, else general
  return get_u32("tokenizer.ggml.tokens", 0); // will be 0 if array; caller may override
}

} // namespace aot
