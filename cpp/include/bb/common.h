// Shared small types for the Budget Beam search core.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bb {

using NodeId = uint32_t;

// A scored node.
struct Neighbor {
  float dist;
  NodeId node;

  NodeId id() const { return node; }
};

// A strict total order on scored nodes: distance, then node id. Float
// distances do tie, and the order property (the list size only decides where
// a search stops) needs every comparison to break ties the same way.
//
// Distances are squared L2: +0, positive or +inf, never negative or NaN. On
// those the bits of a float, read as an unsigned integer, sort like its value,
// so one integer comparison of (bits << 32 | id) gives exactly this order.
inline uint64_t order_key(const Neighbor& a) {
  uint32_t bits;
  std::memcpy(&bits, &a.dist, sizeof bits);
  return (uint64_t{bits} << 32) | a.node;
}
inline bool closer(const Neighbor& a, const Neighbor& b) {
  return order_key(a) < order_key(b);
}
inline Neighbor from_order_key(uint64_t key) {
  const uint32_t bits = static_cast<uint32_t>(key >> 32);
  Neighbor x;
  std::memcpy(&x.dist, &bits, sizeof bits);
  x.node = static_cast<NodeId>(key);
  return x;
}

// Work done so far by one query.
struct Work {
  uint32_t ndist = 0;  // distance computations (CPU cost)
  uint32_t nexp = 0;   // node expansions (one SSD read each on a disk index)
};

constexpr size_t kMaxK = 128;  // largest supported result size

}  // namespace bb
