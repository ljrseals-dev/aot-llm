# aot-llm (C++20)

C++20 reimplementation of [p10node/aot-llm](https://github.com/p10node/aot-llm) — GGUF → single native executable / static C library.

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

## Status

| Deliverable | Status |
|-------------|--------|
| **D1** GGUF array accessors + SPM/BPE tokenizer | **DONE** — `get_string_array` / `get_f32_array` / `get_i32_array`; real priority-merge SPM + rank BPE; ASCII+CJK round-trip tests PASS |
| **D2** Q4_K / Q6_K kernels | **Scalar oracles DONE** (PASS ≤1e-5); AVX2 specializations next |
| **D3** Layer-unrolled codegen | **Structure DONE** — per-layer blocks + unordered_map lookup; full matvec/attention bodies bind when weights are embedded |
| **D4** `--system` two-pass KV bake | **CLI flag present**; full baker + `.incbin` path sketched |
| Metal | Out of scope |

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Tests (current)

```
PASS tokenizer SPM: ASCII + CJK merge/round-trip
PASS tokenizer BPE: merge/round-trip
PASS q4_K  (scalar vs FP32 oracle)
PASS q6_K  (scalar vs FP32 oracle)
test_gguf: ok
```

## CLI

```bash
./build/aot-llm inspect path/to/model.gguf
./build/aot-llm compile --model path/to/model.gguf --output ./my_model
./build/aot-llm tokenize path/to/model.gguf --prompt "Hello"
```

## Layout

```
include/aot/  errors.hpp gguf.hpp kernels.hpp model.hpp tokenizer.hpp codegen.hpp
src/          cli.cpp gguf.cpp model.cpp tokenizer.cpp kernels.cpp codegen.cpp
tests/        test_gguf.cpp test_kernels.cpp test_tokenizer.cpp
scripts/      integration_e2e.sh
```

## Acceptance gate (CONDITIONAL → ALLOW)

1. Tokenizer IDs match `llama-cli --tokenize` on a real GGUF fixture  
2. Q4_K/Q6_K AVX2 matches scalar ≤ 1e-4  
3. Generated binary first-32 greedy tokens byte-identical to llama.cpp  
4. No new runtime deps / silent network / public endpoint  

## License

Apache-2.0. Upstream design: https://github.com/p10node/aot-llm
