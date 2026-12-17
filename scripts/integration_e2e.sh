#!/usr/bin/env bash
set -euo pipefail
FIXTURE="${1:?usage: $0 <fixture.gguf>}"
LLAMA_CLI="${LLAMA_CLI:-llama-cli}"
BUILD="${BUILD_DIR:-./build}"

echo "[1/6] inspect"
"$BUILD/aot-llm" inspect "$FIXTURE" | tee /tmp/aot_inspect.txt

echo "[2/6] tokenizer (stub until full vocab arrays)"
"$BUILD/aot-llm" tokenize "$FIXTURE" --prompt "The quick brown fox" || true

echo "[3/6] kernel oracle"
"$BUILD/test_kernels"

echo "[4/6] codegen smoke"
"$BUILD/aot-llm" compile --model "$FIXTURE" --output /tmp/aot_bin || true

echo "[5/6] note: full greedy diff requires complete layer unroll + real tokenizer"
echo "[6/6] CONDITIONAL: run against real fixture after full vocab parse lands"
