# aot-llm-cpp

C++20 reimplementation of [p10node/aot-llm](https://github.com/p10node/aot-llm) — an ahead-of-time compiler that turns a quantized GGUF language model into a single native executable (or a static C library).

This repository is a **working skeleton** that implements the same CLI surface, four-stage compile pipeline, GGUF mmap parser, SIMD matvec kernels (AVX2 / scalar), and project codegen. Full layer-unrolled inference, complete SentencePiece, Q4_K/Q6_K micro-kernels, `--system` prefix baking, and Metal are left as clearly marked extension points so the architecture stays faithful to the Rust original.

## Status

| Component              | Status                          |
|------------------------|---------------------------------|
| CLI (`compile` / `inspect` / `tokenize`) | Implemented                |
| GGUF v2/v3 mmap parser | Implemented (core types)       |
| ModelSpec extraction   | Implemented                     |
| Q4_0 / Q8_0 matvec     | Implemented (AVX2 + scalar)    |
| RMSNorm / SiLU / RoPE  | Implemented (scalar)            |
| Codegen → CMake project| Implemented (skeleton main)    |
| Tokenizer              | Stub (byte-level fallback)      |
| Full layer unroll      | Not yet                         |
| Q4_K / Q6_K            | Layout only                     |
| `--system` / Metal     | Not yet                         |

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/aot-llm --help
```

## Usage

```bash
# Inspect a GGUF
./build/aot-llm inspect path/to/model.Q4_0.gguf

# Compile to a native binary (generates a CMake project, builds it)
./build/aot-llm compile --model path/to/model.Q4_0.gguf --output ./my_model

# Tokenize (stub)
./build/aot-llm tokenize path/to/model.gguf --prompt "Hello"
```

## Architecture

```
include/aot/
  gguf.hpp          # mmap GGUF v2/v3 parser
  kernels.hpp       # quantized blocks + matvec + RMSNorm/RoPE
  model.hpp         # ModelSpec extraction
  tokenizer.hpp     # vocab interface
  codegen.hpp       # emit CMake project + runtime headers

src/
  cli.cpp           # aot-llm CLI driver
  gguf.cpp / kernels.cpp / model.cpp / tokenizer.cpp / codegen.cpp
```

Generated project layout (after `compile`):

```
<output>.build/
  weights.h         # tensor table + sizes
  rt/kernels.hpp    # embedded runtime kernels
  main.cpp          # entry point
  CMakeLists.txt
```

Weights are currently declared rather than fully inlined (large models exceed practical source size). Production embedding can use `.incbin` or a binary sidecar, matching the “weights in a read-only section, OS lazy map, ~0.2 ms startup” design of the original.

## License

Apache-2.0 / MIT (same dual license spirit as upstream aot-llm).

## Upstream

Original project: https://github.com/p10node/aot-llm  
This port follows the public design and CLI of that repository; it is not affiliated with the upstream authors.
