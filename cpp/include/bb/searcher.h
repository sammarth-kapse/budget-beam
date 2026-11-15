// Resumable best-first graph search.
//
// The search tracks the L closest scored nodes ("results"). A stage ends when
// the closest unexpanded node is farther than the worst result, which is
// exactly where a plain search with ef = L would stop. Raising L and calling
// run_stage again continues the same search: best-first search expands nodes
// in the same order for every L, so L only decides where the search stops.
//
// Scored nodes that fall out of the results go to an unsorted "pile". Widening
// pulls the closest pile entries back in, so nothing is ever re-scored.
#pragma once

#include <limits>
#include <vector>

#include "bb/common.h"
#include "bb/graph.h"

namespace bb {

// Per-worker memory, allocated once and reused across queries.
struct Scratch {
  Scratch(size_t n_nodes, size_t max_list);

  std::vector<uint32_t> visited;   // epoch stamp: node has been scored
  std::vector<uint32_t> expanded;  // epoch stamp: node has been expanded
  uint32_t epoch = 0;
  std::vector<Neighbor> results;     // max-heap on distance, at most L entries
  std::vector<Neighbor> candidates;  // min-heap of nodes waiting to be expanded
  std::vector<Neighbor> pile;        // scored nodes outside the results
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

// What a single-stage search did, step by step: entry t of `ndist` and `hits`
// is the state after t expansions, and expanded[t] is the node expanded next.
// The caller clears it before each query.
struct StepLog {
  float limit = 0;                 // a top-k result this close counts as a hit
  std::vector<Neighbor> expanded;
  std::vector<uint32_t> ndist;
  std::vector<uint8_t> hits;       // top-k entries within `limit`

  void clear() {
    expanded.clear();
    ndist.clear();
    hits.clear();
  }
};

class Searcher {
 public:
  Searcher(const Graph& graph, Scratch& scratch, size_t k);

  // Starts a query: HNSW descent (if any) and the entry node.
  // keep_pile = false skips pile bookkeeping for single-stage (fixed ef) runs.
  void begin(const float* query, bool keep_pile);

  // Raises the list size to `list_size` and searches until the stage converges.
  void run_stage(size_t list_size);

  // A last stage: no stage follows, so nothing is added to the pile.
  void finish(size_t list_size);

  // The k closest nodes found so far, sorted by distance.
  const Neighbor* topk() const { return topk_; }
  size_t topk_size() const { return topk_n_; }
  // All current results (heap order) and the distance of the worst one.
  const std::vector<Neighbor>& results() const { return scratch_.results; }
  float worst() const { return scratch_.results.front().dist; }
  const std::vector<Neighbor>& pile() const { return scratch_.pile; }
  const SearchStats& stats() const { return stats_; }
  size_t k() const { return k_; }

  // Logs every step of later searches (list curves, tests); nullptr stops.
  void record_steps(StepLog* log) { steps_ = log; }

 private:
  NodeId descend();
  void widen(size_t list_size);
  void expand(NodeId u);
  void offer(float dist, NodeId v);
  void note_topk(float dist, NodeId v);
  void log_step(const Neighbor* expanded);
  float score(NodeId v);

  const Graph& graph_;
  Scratch& scratch_;
  const size_t k_;

  const float* query_ = nullptr;
  size_t capacity_ = 0;  // current list size L
  bool keep_pile_ = true;
  Neighbor topk_[kMaxK];
  size_t topk_n_ = 0;
  SearchStats stats_;
  StepLog* steps_ = nullptr;
};

}  // namespace bb
