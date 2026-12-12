#pragma once
#include <cstddef>

namespace Mimir::RuntimeChecks {
// Exact host-buffer classification with runtime ISA selection. IEEE exponent
// bits detect NaN/Inf without arithmetic, including signaling NaNs. Non-IEEE
// builds use std::isfinite; short views use the scalar implementation.
bool allFiniteDispatched(const float *values, std::size_t count);
// Preflight ordered FP32 additions without committing them or allocating a
// result tensor. Detects overflow as well as NaN/Inf in the resulting sums.
bool allFiniteSumDispatched(const float *left, const float *right, std::size_t count);
}
