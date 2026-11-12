// Shared small types for the Budget Beam search core.
#pragma once

#include <cstddef>
#include <cstdint>

namespace bb {

using NodeId = uint32_t;

// A scored node. The top bit of `tagged` marks "already expanded", so the
// flag travels with the node when it moves between the beam and the pile.
constexpr uint32_t kExpandedBit = 1u << 31;
constexpr uint32_t kIdMask = kExpandedBit - 1;

struct Neighbor {
  float dist;
  uint32_t tagged;

  NodeId id() const { return tagged & kIdMask; }
  bool expanded() const { return (tagged & kExpandedBit) != 0; }
};

// Work done so far by one query.
struct Work {
  uint32_t ndist = 0;  // distance computations (CPU cost)
  uint32_t nexp = 0;   // node expansions (one SSD read each on a disk index)
};

constexpr size_t kMaxK = 128;  // largest supported result size

}  // namespace bb
