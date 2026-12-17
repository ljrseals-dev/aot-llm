#pragma once
#include <stdexcept>
#include <string>

namespace aot {

class AotError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class GGUFError    : public AotError { using AotError::AotError; };
class ModelError   : public AotError { using AotError::AotError; };
class KernelError  : public AotError { using AotError::AotError; };
class CodegenError : public AotError { using AotError::AotError; };

}  // namespace aot
