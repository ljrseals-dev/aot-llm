# aot-llm (C++20)

C++20 reimplementation of [p10node/aot-llm](https://github.com/p10node/aot-llm) — GGUF → single native executable / static C library.

This repository ships under the Critic Harness **CONDITIONAL** verdict: the five marked extension points (tokenizer, Q4_K/Q6_K, layer unroll, `--system` bake, Metal) are in progress. Scalar Q4_K/Q6_K oracles pass; full SPM vocab arrays and end-to-end byte-identical greedy remain the gate to **ALLOW**.

## System overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        aot-llm — AOT LLM Compiler                        │
│                                                                          │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐  │
│  │   inspect    │──▶│   compile    │──▶│  C++ source  │──▶│   cc/c++ │  │
│  │  (analyze)   │   │  (codegen)   │   │  + weights   │   │  (gcc)   │  │
│  └──────────────┘   └──────────────┘   └──────────────┘   └────┬─────┘  │
│         │                  │                  │                 │        │
│         ▼                  ▼                  ▼                 ▼        │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐  │
│  │  ModelSpec   │   │   KV blob    │   │  .incbin     │   │  native  │  │
│  │ (tensor map) │   │  (optional)  │   │  (weights)   │   │  binary  │  │
│  └──────────────┘   └──────────────┘   └──────────────┘   └──────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

```mermaid
flowchart TB
    A[GGUF file] -->|mmap| B[GGUF parser]
    B --> C[ModelSpec]
    B --> D[Tokenizer metadata]
    B --> E[Tensor offset table]
    C --> F[Codegen]
    D --> F
    E --> F
    F -->|--system flag| G[Two-pass bake]
    G --> H[KV cache blob]
    F --> I[emit .cpp]
    H --> I
    I --> J[emit weights.incbin]
    J --> K[c++ -O3 -march=native]
    K --> L[native binary]
    L --> M[greedy/sampling inference]
    M --> N[byte-identical to llama.cpp]
```

## Status (CONDITIONAL)

| Gap              | Status                                      |
|------------------|---------------------------------------------|
| Tokenizer        | SPM/BPE surface + GGUF load; full vocab arrays pending |
| Q4_0 / Q8_0      | Working (AVX2 + scalar)                     |
| Q4_K / Q6_K      | Scalar dequant + integer dot; oracle tests  |
| Layer unroll     | Codegen emits offset table + skeleton main  |
| `--system` bake  | CLI flag plumbing; two-pass path sketched   |
| Metal            | Out of scope this cycle                     |

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## CLI

```bash
./build/aot-llm inspect path/to/model.gguf
./build/aot-llm compile --model path/to/model.gguf --output ./my_model
./build/aot-llm tokenize path/to/model.gguf --prompt "Hello"
```

## Architecture

```
include/aot/
  errors.hpp      gguf.hpp      kernels.hpp
  model.hpp       tokenizer.hpp codegen.hpp
src/
  cli.cpp  gguf.cpp  model.cpp  tokenizer.cpp  kernels.cpp  codegen.cpp
tests/
  test_gguf.cpp  test_kernels.cpp
scripts/
  integration_e2e.sh
```

## Acceptance gate (upgrade CONDITIONAL → ALLOW)

1. Tokenizer IDs match `llama-cli --tokenize` on a fixed fixture.
2. `test_kernels` PASS for Q4_K and Q6_K (≤ 1e-5 vs FP32 oracle).
3. Generated binary first-32 greedy tokens byte-identical to llama.cpp.
4. No new runtime deps, no silent network fetch, no public endpoint.

## License

Apache-2.0. Upstream design: https://github.com/p10node/aot-llm
