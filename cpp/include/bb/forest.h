// A gradient-boosted tree ensemble stored as flat arrays, so one prediction
// is a few cache-friendly pointer walks with no Python in the way.
#pragma once

#include <algorithm>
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

  // Optional monotone output map (variant E2), one per value of the input
  // `map_input` (the checkpoint): the sum is mapped piecewise linearly through
  // knots map_x / map_y[map_start[s], map_start[s + 1]), constant outside them,
  // as np.interp does. map_input < 0: no map (the default models).
  int32_t map_input = -1;
  std::vector<int32_t> map_start;  // n_maps + 1 offsets into map_x / map_y
  std::vector<double> map_x;       // increasing within each map
  std::vector<double> map_y;       // non-decreasing within each map

  double raw(const float* x) const {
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

  double predict(const float* x) const {
    const double sum = raw(x);
    return map_input < 0 ? sum : mapped(sum, x[map_input]);
  }

  double mapped(double sum, float key) const {
    const int n_maps = static_cast<int>(map_start.size()) - 1;
    const int s = std::min(std::max(static_cast<int>(key), 0), n_maps - 1);
    const double* xs = map_x.data() + map_start[s];
    const double* ys = map_y.data() + map_start[s];
    const int n = map_start[s + 1] - map_start[s];
    if (sum <= xs[0]) return ys[0];
    if (sum >= xs[n - 1]) return ys[n - 1];
    const int j = static_cast<int>(std::upper_bound(xs, xs + n, sum) - xs);  // xs[j-1] <= sum < xs[j]
    const double slope = (ys[j] - ys[j - 1]) / (xs[j] - xs[j - 1]);  // np.interp's formula
    return slope * (sum - xs[j - 1]) + ys[j - 1];
  }
};

}  // namespace bb
