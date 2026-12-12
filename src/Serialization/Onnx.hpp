#pragma once
#include "Serialization.hpp"
#include <functional>
namespace Mimir::Serialization {
// Export sequential FLOAT graphs as IR 8 / opset 13.
// Import reconstructs supported foreign DAGs from their declared operations.
bool save_onnx(Model &, const std::string &, const SaveOptions &, std::string *,
               const std::function<void(const std::string &)> &before_publish = {});
bool load_onnx(Model &, const std::string &, const LoadOptions &, std::string *);
} // namespace Mimir::Serialization
