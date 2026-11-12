// Squared L2 distance. On unit vectors this equals 2 - 2*cosine.
#pragma once

#include <cstddef>

namespace bb {

#ifndef BB_ACC
#define BB_ACC 32
#endif

// Independent partial sums let the compiler keep several vector accumulators
// (NEON on Apple Silicon, AVX on x86) without -ffast-math.
inline float l2sq(const float* a, const float* b, size_t dim) {
  constexpr size_t kLanes = BB_ACC;
  float acc[kLanes] = {};
  size_t i = 0;
  for (; i + kLanes <= dim; i += kLanes) {
    for (size_t j = 0; j < kLanes; ++j) {
      const float t = a[i + j] - b[i + j];
      acc[j] += t * t;
    }
  }
  float sum = 0;
  for (size_t j = 0; j < kLanes; ++j) sum += acc[j];
  for (; i < dim; ++i) {
    const float t = a[i] - b[i];
    sum += t * t;
  }
  return sum;
}

}  // namespace bb
