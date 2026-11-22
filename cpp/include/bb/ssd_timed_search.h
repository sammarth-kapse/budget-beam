// Timed and instrumented passes on the SSD search (task K1-a): TimedSearch
// (bb/timed_search.h) with each expansion reading its node's record from the
// node file, uncached. The read is inside each query's timed region, like any
// other work of the query; no clock or counter is added to the timed loop.
#pragma once

#include <string>

#include "bb/features.h"
#include "bb/graph.h"
#include "bb/ssd_reader.h"
#include "bb/ssd_runner.h"
#include "bb/ssd_searcher.h"
#include "bb/timed_search.h"

namespace bb {

class SsdTimedSearch {
 public:
  // graph: the in-RAM graph (its vectors are used, its adjacency never);
  // path: its node file (bb/ssd_searcher.h: NodeLayout, block `block`).
  SsdTimedSearch(const Graph& graph, const std::string& path, size_t k, size_t max_list,
                 size_t block);

  void run_pass(const float* queries, size_t n_queries, const TimedRun& run,
                double* seconds, int32_t* ids, float* dists, int32_t* stop_stage,
                int32_t* final_list, uint32_t* work, int32_t* n_checks);

  void run_instrumented_pass(const float* queries, size_t n_queries, const TimedRun& run,
                             double* seconds, double* feature_s, double* policy_s,
                             int32_t* model_calls, int32_t* final_list, uint32_t* work,
                             int32_t* n_checks);

  // Node v's record, read and parsed as an expansion reads it.
  const void* read_record(NodeId v) { return searcher_.read_record(v); }
  const NodeLayout& layout() const { return layout_; }
  uint64_t file_bytes() const { return reader_.file_bytes(); }

 private:
  static Graph without_adjacency(const Graph& graph);

  const Graph graph_;  // the caller's view, with adj = nullptr
  const size_t k_;
  const NodeLayout layout_;
  SsdReader reader_;
  Scratch scratch_;
  SsdSearcher searcher_;
  FeatureExtractor features_;
};

}  // namespace bb
