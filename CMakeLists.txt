cmake_minimum_required(VERSION 3.20)
project(aot-llm-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AOT_ENABLE_AVX2 "Enable AVX2 kernels on x86-64" ON)
option(AOT_ENABLE_NEON "Enable NEON kernels on ARM64" ON)

add_library(aot_core STATIC
  src/gguf.cpp
  src/kernels.cpp
  src/codegen.cpp
  src/model.cpp
  src/tokenizer.cpp
)

target_include_directories(aot_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(aot_core PRIVATE
  -Wall -Wextra -O2
)

if(AOT_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(aot_core PRIVATE -mavx2 -mfma)
  target_compile_definitions(aot_core PUBLIC AOT_HAS_AVX2=1)
endif()

if(AOT_ENABLE_NEON AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  target_compile_definitions(aot_core PUBLIC AOT_HAS_NEON=1)
endif()

add_executable(aot-llm src/cli.cpp)
target_link_libraries(aot-llm PRIVATE aot_core)

enable_testing()
add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE aot_core)
add_test(NAME test_gguf COMMAND test_gguf)

install(TARGETS aot-llm RUNTIME DESTINATION bin)
install(DIRECTORY include/aot DESTINATION include)
