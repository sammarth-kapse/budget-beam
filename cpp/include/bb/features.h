// Search-state features read at each checkpoint.
//
// One extractor is used for both offline traces and online serving, so the
// model always sees features computed by the same code it was trained on.
#pragma once

#include <array>

#include "bb/common.h"
#include "bb/searcher.h"

namespace bb {

enum Feature : int {
  kStage = 0,         // checkpoint index
  kLog2List,          // log2 of the current list size
  kLogDist,           // log(distance computations so far)
  kLogExp,            // log(nodes expanded so far)
  kD1,                // distance to the best result
  kDk,                // distance to the k-th result
  kDkMinusD1,
  kDkOverD1,
  kDkDrop,            // relative drop of Dk since the previous checkpoint
  kD1Drop,            // relative drop of D1 since the previous checkpoint
  kOverlapPrev,       // top-k shared with the previous checkpoint
  kStable,            // consecutive checkpoints with an unchanged top-k
  kOverlapFirst,      // top-k shared with the first checkpoint
  kDkOverFirstDk,
  kFirstMean,         // mean of the first distances scored
  kFirstMin,          // min of the first distances scored
  kDmid,              // distance to the (k/2)-th result
  kFrontierClose,     // log1p(scored non-result nodes within 10% of Dk)
  kSinceChange,       // log1p(distance computations since the top-k changed)
  kStageInserts,      // top-k changes during the last stage
  kWorstOverDk,       // beam's worst distance over Dk
  kNumFeatures
};

const char* feature_name(int index);

// Scale-free view of a feature vector (variant E3, used by the gain model
// only): the raw distance features d1, dk, dk_minus_d1, d_mid and first_min
// divided by the query's own scale, first_mean (the mean of its first
// kFirstWindow distances scored). first_mean itself and every other feature
// are copied unchanged. `in` and `out` may be the same array.
void scale_free(const float* in, float* out);

class FeatureExtractor {
 public:
  void reset();  // call once per query

  // Fills out[0..kNumFeatures) from the searcher's state after a stage.
  void extract(const Searcher& searcher, int stage, size_t list_size, float* out);

 private:
  std::array<NodeId, kMaxK> prev_ids_{};
  std::array<NodeId, kMaxK> first_ids_{};
  size_t prev_n_ = 0;
  size_t first_n_ = 0;
  float prev_d1_ = 0;
  float prev_dk_ = 0;
  float first_dk_ = 0;
  int stable_ = 0;
  bool has_prev_ = false;
};

}  // namespace bb
