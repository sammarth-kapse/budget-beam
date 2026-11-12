// A read-only proximity graph: vectors plus a fixed-degree adjacency table.
// The struct only holds views; the caller (Python) owns the memory.
#pragma once

#include <cstddef>
#include <cstdint>

#include "bb/common.h"

namespace bb {

struct Graph {
  size_t n = 0;
  size_t dim = 0;
  size_t degree = 0;               // slots per node in `adj`, padded with -1
  const float* vectors = nullptr;  // (n, dim), row-major
  const int32_t* adj = nullptr;    // (n, degree) base-layer neighbours

  // HNSW upper layers. A node of level L owns L blocks of `up_m` slots,
  // starting at up_nb[up_ptr[node]]. Single-layer graphs set max_level = 0.
  const int64_t* up_ptr = nullptr;  // (n + 1)
  const int32_t* up_nb = nullptr;
  size_t up_m = 0;

  NodeId entry = 0;
  int max_level = 0;

  const float* vec(NodeId v) const { return vectors + size_t(v) * dim; }
  const int32_t* nbrs(NodeId v) const { return adj + size_t(v) * degree; }
  const int32_t* up_nbrs(NodeId v, int level) const {
    return up_nb + up_ptr[v] + size_t(level - 1) * up_m;
  }
};

}  // namespace bb
