#include "aot/gguf.hpp"
#include "aot/model.hpp"
#include "aot/codegen.hpp"
#include "aot/kernels.hpp"
#include "aot/tokenizer.hpp"
#include <iostream>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace aot;

static void usage() {
  std::cerr
    << "aot-llm-cpp — C++20 rewrite of p10node/aot-llm (skeleton)\n"
    << "Usage:\n"
    << "  aot-llm compile --model <path.gguf> --output <path> [--lib] [--target <triple>]\n"
    << "  aot-llm inspect <path.gguf>\n"
    << "  aot-llm tokenize <path.gguf> --prompt <text>\n";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 1;
  }
  std::string cmd = argv[1];

  if (cmd == "compile") {
    std::string model, output, target = "native";
    bool as_lib = false;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--model" && i + 1 < argc) model = argv[++i];
      else if (a == "--output" && i + 1 < argc) output = argv[++i];
      else if (a == "--target" && i + 1 < argc) target = argv[++i];
      else if (a == "--lib") as_lib = true;
    }
    if (model.empty() || output.empty()) {
      std::cerr << "compile requires --model and --output\n";
      return 1;
    }
    try {
      std::cout << "[1/4] parsing " << model << " ...\n";
      GGUF g(model);
      auto& h = g.header();
      std::cout << "      GGUF v" << h.version
                << " | tensors " << h.tensor_count
                << " | kv " << h.kv_count << "\n";
      auto spec = extract_spec(g);
      std::cout << "      " << spec.arch
                << " | dim " << spec.dim
                << " hidden " << spec.hidden_dim
                << " layers " << spec.n_layers
                << " heads " << spec.n_heads << "/" << spec.n_kv_heads
                << " vocab " << spec.vocab_size << "\n";
      std::cout << "      kernels: " << kernel_backend_name() << "\n";

      std::string build_dir = output + ".build";
      std::cout << "[2/4] tokenizer (stub)\n";
      Tokenizer tok = Tokenizer::from_gguf(g);
      std::cout << "[3/4] generating project in " << build_dir << "\n";
      Codegen cg(g, spec, build_dir, as_lib);
      cg.emit();

      std::cout << "[4/4] building with cmake ...\n";
      std::string cmake_cmd =
        "cmake -S " + build_dir + " -B " + build_dir + "/out -DCMAKE_BUILD_TYPE=Release"
        " && cmake --build " + build_dir + "/out -j";
      int rc = std::system(cmake_cmd.c_str());
      if (rc != 0) {
        std::cerr << "build failed\n";
        return 1;
      }
      if (!as_lib) {
        std::filesystem::path src = build_dir + "/out/model";
        if (std::filesystem::exists(src)) {
          std::filesystem::copy_file(src, output,
            std::filesystem::copy_options::overwrite_existing);
          std::cout << "done: " << output << "\n";
        } else {
          std::cout << "done: build tree at " << build_dir << "/out\n";
        }
      } else {
        std::cout << "done: static lib under " << build_dir << "/out\n";
      }
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 1;
    }
  }

  if (cmd == "inspect") {
    if (argc < 3) {
      std::cerr << "inspect requires a GGUF path\n";
      return 1;
    }
    try {
      GGUF g(argv[2]);
      auto& h = g.header();
      std::cout << "GGUF v" << h.version
                << " | tensors " << h.tensor_count
                << " | kv " << h.kv_count << "\n";
      auto spec = extract_spec(g);
      std::cout << "arch=" << spec.arch
                << " dim=" << spec.dim
                << " hidden=" << spec.hidden_dim
                << " layers=" << spec.n_layers
                << " heads=" << spec.n_heads << "/" << spec.n_kv_heads
                << " vocab=" << spec.vocab_size
                << " ctx=" << spec.context_length << "\n";
      std::cout << "tensors:\n";
      for (auto& t : g.tensors()) {
        std::cout << "  " << t.name
                  << " type=" << t.ggml_type
                  << " dims=[";
        for (size_t i = 0; i < t.dims.size(); ++i) {
          std::cout << t.dims[i] << (i + 1 < t.dims.size() ? "," : "");
        }
        std::cout << "] offset=" << t.offset
                  << " nbytes=" << tensor_nbytes(t) << "\n";
      }
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 1;
    }
  }

  if (cmd == "tokenize") {
    std::string model, prompt;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
      else if (model.empty() && a[0] != '-') model = a;
    }
    if (model.empty()) {
      std::cerr << "tokenize requires a GGUF path\n";
      return 1;
    }
    try {
      GGUF g(model);
      Tokenizer tok = Tokenizer::from_gguf(g);
      auto ids = tok.encode(prompt.empty() ? "test" : prompt);
      std::cout << "tokens (" << ids.size() << "):";
      for (auto id : ids) std::cout << " " << id;
      std::cout << "\n";
      std::cout << "decoded: " << tok.decode(ids) << "\n";
      return 0;
    } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 1;
    }
  }

  std::cerr << "unknown command: " << cmd << "\n";
  usage();
  return 1;
}
