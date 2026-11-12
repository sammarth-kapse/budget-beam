// Resumable best-first graph search.
//
// The search keeps a sorted "beam" of the L closest scored nodes. A stage ends
// when every node in the beam has been expanded, which is exactly where a
// plain search with ef = L would stop. Raising L and calling run_stage again
// continues the same search: best-first search expands nodes in the same order
// for every L, so L only decides where the search stops.
//
// Scored nodes that do not fit in the beam go to an unsorted "pile". Widening
// the beam pulls the closest pile entries back in, so nothing is re-scored.
#pragma once

#include <limits>
#include <vector>

#include "bb/common.h"
#include "bb/graph.h"

namespace bb {

// Per-worker memory, allocated once and reused across queries.
struct Scratch {
  Scratch(size_t n_nodes, size_t max_list);

  std::vector<uint32_t> visited;  // epoch stamp per node
  uint32_t epoch = 0;
  std::vector<Neighbor> beam;
  std::vector<Neighbor> pile;
};

// Running statistics the stopping policies read at checkpoints.
struct SearchStats {
  Work work;
  uint32_t stage_topk_inserts = 0;   // top-k changes during the current stage
  uint32_t last_topk_change = 0;     // ndist when the top-k last changed
  uint32_t first_n = 0;              // first distances seen (up to kFirstWindow)
  float first_sum = 0;
  float first_min = std::numeric_limits<float>::infinity();
};

constexpr uint32_t kFirstWindow = 64;

class Searcher {
 public:
  Searcher(const Graph& graph, Scratch& scratch, size_t k);

  // Starts a query: HNSW descent (if any) and the entry node.
  // keep_pile = false skips pile bookkeeping for single-stage (fixed ef) runs.
  void begin(const float* query, bool keep_pile);

  // Widens the beam to `list_size` and searches until the stage converges.
  void run_stage(size_t list_size);

  const Neighbor* beam() const { return beam_; }
  size_t beam_size() const { return size_; }
  const std::vector<Neighbor>& pile() const { return scratch_.pile; }
  const SearchStats& stats() const { return stats_; }
  size_t k() const { return k_; }

  // Node ids in expansion order; filled only when enabled (used by tests).
  void record_expansions(std::vector<NodeId>* sink) { expansions_ = sink; }

 private:
  NodeId descend();
  void widen(size_t list_size);
  void expand(NodeId u);
  void offer(float dist, NodeId v);
  float score(NodeId v);

  const Graph& graph_;
  Scratch& scratch_;
  const size_t k_;

  const float* query_ = nullptr;
  Neighbor* beam_ = nullptr;
  size_t size_ = 0;      // entries in the beam
  size_t capacity_ = 0;  // current list size L
  size_t cursor_ = 0;    // first unexpanded entry; == size_ when converged
  bool keep_pile_ = true;
  SearchStats stats_;
  std::vector<NodeId>* expansions_ = nullptr;
};

}  // namespace bb
