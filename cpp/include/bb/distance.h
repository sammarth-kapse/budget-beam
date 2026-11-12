// Squared L2 distance. On unit vectors this equals 2 - 2*cosine.
#pragma once

#include <cstddef>

namespace bb {

// Eight independent accumulators let the compiler vectorize the loop
// (AVX on x86, NEON on Apple Silicon) without -ffast-math.
inline float l2sq(const float* a, const float* b, size_t dim) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    for (size_t j = 0; j < 8; ++j) {
      const float t = a[i + j] - b[i + j];
      acc[j] += t * t;
    }
  }
  float sum = 0;
  for (size_t j = 0; j < 8; ++j) sum += acc[j];
  for (; i < dim; ++i) {
    const float t = a[i] - b[i];
    sum += t * t;
  }
  return sum;
}

}  // namespace bb
