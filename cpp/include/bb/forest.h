// A gradient-boosted tree ensemble stored as flat arrays, so one prediction
// is a few cache-friendly pointer walks with no Python in the way.
#pragma once

#include <cstdint>
#include <vector>

namespace bb {

struct Forest {
  // One entry per node across all trees. feature < 0 marks a leaf.
  std::vector<int32_t> feature;
  std::vector<double> threshold;   // go left when x <= threshold
  std::vector<int32_t> left;
  std::vector<int32_t> right;
  std::vector<double> value;       // leaf output
  std::vector<uint8_t> nan_left;   // where missing values go
  std::vector<int32_t> roots;      // index of each tree's root node
  double base = 0;                 // constant added to every prediction

  double predict(const float* x) const {
    double sum = base;
    for (const int32_t root : roots) {
      int32_t i = root;
      while (feature[i] >= 0) {
        const double v = x[feature[i]];
        const bool go_left = (v != v) ? nan_left[i] != 0 : v <= threshold[i];
        i = go_left ? left[i] : right[i];
      }
      sum += value[i];
    }
    return sum;
  }
};

}  // namespace bb
