// Squared L2 distance. On unit vectors this equals 2 - 2*cosine.
//
// The NEON path (arm64) is explicit: 8 accumulators of 4 lanes, fused
// multiply-add, and a fixed order for the final sums. That order is the one
// clang 17 chose for the portable loop below in the module that built the
// Nov 15 caches (read from its machine code), so on arm64 every distance is
// bit-identical to those caches (tests/test_kernel.py pins it). Elsewhere, or
// with -DBB_PORTABLE_L2, the portable loop runs; how the compiler groups its
// sums then decides the last bits.
#pragma once

#include <cstddef>

#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(BB_PORTABLE_L2)
#include <arm_neon.h>
#define BB_L2_NEON 1
#endif

namespace bb {

#ifndef BB_ACC
#define BB_ACC 32
#endif

// Independent partial sums let the compiler keep several vector accumulators
// without -ffast-math.
inline float l2sq_portable(const float* a, const float* b, size_t dim) {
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

#ifdef BB_L2_NEON

// The project builds with -fassociative-math, which would let the compiler
// regroup these sums. Every add below sits under this pragma, so none are
// regrouped (arm_neon.h's vaddq_f32 is outside it, hence plain operators).
#if defined(__clang__)
#define BB_EXACT_SUMS _Pragma("clang fp reassociate(off) contract(off)")
#else
#define BB_EXACT_SUMS
#endif

namespace detail {

inline float32x4_t sq_acc(float32x4_t acc, const float* a, const float* b) {
  BB_EXACT_SUMS
  const float32x4_t t = vld1q_f32(a) - vld1q_f32(b);
  return vfmaq_f32(acc, t, t);
}

// (l0 + l1) + (l2 + l3)
inline float pairwise4(float32x4_t v) {
  BB_EXACT_SUMS
  return (vgetq_lane_f32(v, 0) + vgetq_lane_f32(v, 1)) +
         (vgetq_lane_f32(v, 2) + vgetq_lane_f32(v, 3));
}

}  // namespace detail

inline float l2sq_neon(const float* a, const float* b, size_t dim) {
  BB_EXACT_SUMS
  using detail::sq_acc;
  float sum = 0;
  size_t i = 0;
  if (dim >= 32) {
    float32x4_t c[8];
    for (auto& x : c) x = vdupq_n_f32(0);
    for (; i + 32 <= dim; i += 32) {
      for (int v = 0; v < 8; ++v) c[v] = sq_acc(c[v], a + i + 4 * v, b + i + 4 * v);
    }
    sum = detail::pairwise4(((c[0] + c[4]) + (c[2] + c[6])) +
                            ((c[1] + c[5]) + (c[3] + c[7])));
  }
  const size_t rest = dim - i;
  if (rest >= 16) {  // blocks of 16 lanes, the running sum in lane 0
    float32x4_t c0 = vsetq_lane_f32(sum, vdupq_n_f32(0), 0);
    float32x4_t c1 = vdupq_n_f32(0), c2 = c1, c3 = c1;
    for (; i + 16 <= dim; i += 16) {
      c0 = sq_acc(c0, a + i, b + i);
      c1 = sq_acc(c1, a + i + 4, b + i + 4);
      c2 = sq_acc(c2, a + i + 8, b + i + 8);
      c3 = sq_acc(c3, a + i + 12, b + i + 12);
    }
    sum = detail::pairwise4((c3 + c2) + (c1 + c0));
  }
  if (dim - i >= 4) {  // blocks of 4 lanes, the running sum in lane 0
    float32x4_t c0 = vsetq_lane_f32(sum, vdupq_n_f32(0), 0);
    for (; i + 4 <= dim; i += 4) c0 = sq_acc(c0, a + i, b + i);
    sum = detail::pairwise4(c0);
  }
  for (; i < dim; ++i) {
    const float t = a[i] - b[i];
    sum = __builtin_fmaf(t, t, sum);
  }
  return sum;
}

inline float l2sq(const float* a, const float* b, size_t dim) {
  return l2sq_neon(a, b, dim);
}

#else

inline float l2sq(const float* a, const float* b, size_t dim) {
  return l2sq_portable(a, b, dim);
}

#endif

}  // namespace bb
