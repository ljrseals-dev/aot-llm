#pragma once
#include "aot/gguf.hpp"
#include "aot/model.hpp"
#include <filesystem>
#include <string>

namespace aot {

class Codegen {
public:
  Codegen(const GGUF& g, const ModelSpec& spec, const std::string& out_dir,
          bool as_lib = false);

  void emit();

private:
  const GGUF& g_;
  ModelSpec spec_;
  std::filesystem::path out_;
  bool as_lib_;

  void emit_weights_header();
  void emit_runtime_headers();
  void emit_main_or_lib();
  void emit_build_file();
  void emit_readme();
};

} // namespace aot
