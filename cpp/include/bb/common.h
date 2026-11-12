// Shared small types for the Budget Beam search core.
#pragma once

#include <cstddef>
#include <cstdint>

namespace bb {

using NodeId = uint32_t;

// A scored node.
struct Neighbor {
  float dist;
  NodeId node;

  NodeId id() const { return node; }
};

// Work done so far by one query.
struct Work {
  uint32_t ndist = 0;  // distance computations (CPU cost)
  uint32_t nexp = 0;   // node expansions (one SSD read each on a disk index)
};

constexpr size_t kMaxK = 128;  // largest supported result size

}  // namespace bb
