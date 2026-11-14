// Runs queries through a stage schedule under a stopping policy.
//
// Three entry points share one per-query loop:
//   trace_batch  - run every stage, record features and results (training data)
//   search_batch - run under a policy, in parallel, untimed
//   time_batch   - run several policies per query, single thread, timed
#pragma once

#include <vector>

#include "bb/graph.h"
#include "bb/policy.h"
#include "bb/searcher.h"

namespace bb {

struct QueryResult {
  int stop_stage = 0;
  int n_checks = 0;  // policy calls made
  Work work;
};

// Where one query's per-stage records go in trace mode. Any pointer may be null.
struct TraceSink {
  float* feats = nullptr;    // (n_stages, kNumFeatures)
  int32_t* ids = nullptr;    // (n_stages, k)
  float* dists = nullptr;    // (n_stages, k)
  uint32_t* work = nullptr;  // (n_stages, 2): ndist, nexp
  float* secs = nullptr;     // (n_stages): seconds since the query started
};

// A policy of nullptr means "never stop": run the whole schedule.
QueryResult run_query(Searcher& searcher, FeatureExtractor& features,
                      const std::vector<int>& schedule, const Policy* policy,
                      const float* query, int32_t* out_ids, float* out_dists,
                      TraceSink* sink = nullptr, float price_scale = 1.f);

void trace_batch(const Graph& graph, const float* queries, size_t n_queries,
                 const std::vector<int>& schedule, size_t k, int threads,
                 float* feats, int32_t* ids, float* dists, uint32_t* work,
                 float* secs);

void search_batch(const Graph& graph, const float* queries, size_t n_queries,
                  const std::vector<int>& schedule, const Policy* policy, size_t k,
                  int threads, int32_t* ids, float* dists, int32_t* stop_stage,
                  uint32_t* work);

struct TimedRun {
  std::vector<int> schedule;
  const Policy* policy = nullptr;
};

// Makes `reps` passes; each pass runs every entry of `runs` over all queries.
// Keeps each query's fastest time. Timings are cold-cache, as on a server.
// Outputs are indexed [run][query].
void time_batch(const Graph& graph, const float* queries, size_t n_queries,
                const std::vector<TimedRun>& runs, size_t k, int reps,
                double* seconds, int32_t* ids, float* dists, int32_t* stop_stage,
                uint32_t* work, int32_t* n_checks);

// Re-plays a policy over saved trace features (no search). Used to check that
// offline decisions match what the live loop does.
void replay_batch(const Policy& policy, const float* feats, const uint32_t* work,
                  size_t n_queries, int n_stages, int32_t* stop_stage);

// Raw policy scores at every (query, stage) of a trace, for knob sweeps.
void score_batch(const Policy& policy, const float* feats, const uint32_t* work,
                 size_t n_queries, int n_stages, float* scores);

// Calls fn(index, worker_id) for index in [0, n) on `threads` threads.
template <typename Fn>
void parallel_for(size_t n, int threads, Fn&& fn);

}  // namespace bb

#include "bb/parallel.inl"
