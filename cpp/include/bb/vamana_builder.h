// Builds a Vamana graph (DiskANN's in-memory index) the way the authors'
// library does (microsoft/DiskANN, branch cpp_main @ 78256bb, src/index.cpp):
// start from an empty graph at the medoid, insert every point once with
// GreedySearch + RobustPrune, add back-edges with 1.3x slack, then prune
// nodes left above R. RobustPrune raises alpha from 1 by factors of 1.2 up to
// the given alpha, which is how the library folds the paper's two passes
// (alpha = 1, then alpha) into one. Distances are squared L2, as in the library.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "bb/common.h"

namespace bb {

struct VamanaParams {
  size_t r = 64;          // out-degree bound (library: max_degree)
  size_t build_l = 100;   // search list size while building (library: Lbuild)
  size_t build_c = 750;   // candidates kept for pruning (library: max_occlusion_size)
  float alpha = 1.2f;     // pruning slack, applied to squared distances
  float slack = 1.3f;     // back-edges append freely up to slack * r (GRAPH_SLACK_FACTOR)
  uint64_t seed = 100;    // insertion order (the paper's random permutation)
};

struct VamanaGraph {
  size_t degree = 0;          // = r
  std::vector<int32_t> adj;   // (n, degree), padding -1 after each row's ids
  NodeId entry = 0;           // the medoid
};

// RobustPrune (paper Algorithm 2, library occlude_list) of `node` over `pool`,
// whose distances are to `node`. Returns at most r out-neighbours.
std::vector<NodeId> robust_prune(const float* vectors, size_t dim, NodeId node,
                                 std::vector<Neighbor> pool, float alpha, size_t r,
                                 size_t max_candidates);

class VamanaBuilder {
 public:
  VamanaBuilder(const float* vectors, size_t n, size_t dim, const VamanaParams& params);
  ~VamanaBuilder();

  VamanaGraph build(int threads);

 private:
  struct Worker;

  const float* vec(NodeId v) const { return vectors_ + size_t(v) * dim_; }
  NodeId medoid() const;
  void greedy_search(Worker& w, const float* query) const;
  std::vector<NodeId> prune(NodeId node, std::vector<Neighbor> pool) const;
  std::vector<Neighbor> scored(NodeId node, const std::vector<NodeId>& ids) const;
  void add_back_edges(NodeId node, const std::vector<NodeId>& out, Worker& w);

  const float* vectors_;
  size_t n_, dim_;
  VamanaParams params_;
  NodeId entry_ = 0;
  std::vector<std::vector<NodeId>> nbrs_;
  std::unique_ptr<std::mutex[]> locks_;
};

}  // namespace bb
