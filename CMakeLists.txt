cmake_minimum_required(VERSION 3.20)
project(aot-llm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AOT_BUILD_TESTS  "Build test targets"  ON)
option(AOT_ENABLE_AVX2  "Enable AVX2 kernels" ON)

add_library(aot_core STATIC
  src/gguf.cpp
  src/model.cpp
  src/tokenizer.cpp
  src/kernels.cpp
  src/codegen.cpp
)
target_include_directories(aot_core PUBLIC include)
target_compile_options(aot_core PRIVATE -Wall -Wextra -O2)

if(AOT_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(aot_core PRIVATE -mavx2 -mfma)
  target_compile_definitions(aot_core PUBLIC AOT_HAS_AVX2=1)
endif()

add_executable(aot-llm src/cli.cpp)
target_link_libraries(aot-llm PRIVATE aot_core)

if(AOT_BUILD_TESTS)
  enable_testing()
  add_executable(test_gguf tests/test_gguf.cpp)
  target_link_libraries(test_gguf PRIVATE aot_core)
  add_test(NAME test_gguf COMMAND test_gguf)

  add_executable(test_kernels tests/test_kernels.cpp)
  target_link_libraries(test_kernels PRIVATE aot_core)
  add_test(NAME test_kernels COMMAND test_kernels)

  add_executable(test_tokenizer tests/test_tokenizer.cpp)
  target_link_libraries(test_tokenizer PRIVATE aot_core)
  add_test(NAME test_tokenizer COMMAND test_tokenizer)
endif()

install(TARGETS aot-llm RUNTIME DESTINATION bin)
install(DIRECTORY include/aot DESTINATION include)
