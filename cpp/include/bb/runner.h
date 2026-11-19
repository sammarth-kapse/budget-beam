// Runs queries through a stage schedule under a stopping policy.
//
// Entry points that share one per-query loop:
//   trace_batch  - run every stage, record features and results (training data)
//   search_batch - run under a policy, in parallel, untimed
//   TimedSearch  - timed passes, one run at a time (bb/timed_search.h)
#pragma once

#include <vector>

#include "bb/graph.h"
#include "bb/policy.h"
#include "bb/searcher.h"

namespace bb {

struct QueryResult {
  int stop_stage = 0;
  int final_list = 0;  // list size the search ended at
  int n_checks = 0;    // policy calls made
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

// Where an instrumented pass's time went, per query (bb/timed_search.h).
struct QueryProbe {
  double feature_s = 0;  // inside FeatureExtractor::extract
  double policy_s = 0;   // inside the policy's decisions, model calls included
  int model_calls = 0;   // forest evaluations (Policy::model_calls)
};

// A policy of nullptr means "never stop": run the whole schedule.
QueryResult run_query(Searcher& searcher, FeatureExtractor& features,
                      const std::vector<int>& schedule, const Policy* policy,
                      const float* query, int32_t* out_ids, float* out_dists,
                      TraceSink* sink = nullptr, float price_scale = 1.f);

// run_query (no trace sink, no load scaling) with clocks around features and
// policy calls (cpp/src/probed_query.cpp). Used only by instrumented passes.
QueryResult run_query_probed(Searcher& searcher, FeatureExtractor& features,
                             const std::vector<int>& schedule, const Policy* policy,
                             const float* query, QueryProbe& out);

// Each checkpoint an instrumented run reached: its stage, the seconds since the
// query began when its stage, features and decision were done, and the work.
struct StageProbe {
  std::vector<int> stage;
  std::vector<double> seconds;
  std::vector<Work> work;
};

// run_query_probed plus a clock at every checkpoint (the app's time axis, task U1).
QueryResult run_query_probed_stages(Searcher& searcher, FeatureExtractor& features,
                                    const std::vector<int>& schedule, const Policy* policy,
                                    const float* query, QueryProbe& out, StageProbe& stages);

void trace_batch(const Graph& graph, const float* queries, size_t n_queries,
                 const std::vector<int>& schedule, size_t k, int threads,
                 float* feats, int32_t* ids, float* dists, uint32_t* work,
                 float* secs);

// price_scale, when given, holds one multiplier on the price per query
// (Checkpoint::price_scale); null means 1 for every query. The three untimed
// batch entry points take it; the timed loop (bb/timed_search.h) does not.
void search_batch(const Graph& graph, const float* queries, size_t n_queries,
                  const std::vector<int>& schedule, const Policy* policy, size_t k,
                  int threads, int32_t* ids, float* dists, int32_t* stop_stage,
                  int32_t* final_list, uint32_t* work,
                  const float* price_scale = nullptr);

// Re-plays a policy over saved trace features (no search). Used to check that
// offline decisions match what the live loop does.
void replay_batch(const Policy& policy, const float* feats, const uint32_t* work,
                  size_t n_queries, int n_stages, int32_t* stop_stage,
                  const float* price_scale = nullptr);

// Forest evaluations per query along the replayed path (the live loop's
// path, including a one-shot finish at the first checkpoint).
void model_call_batch(const Policy& policy, const float* feats, const uint32_t* work,
                      size_t n_queries, int n_stages, int32_t* calls,
                      const float* price_scale = nullptr);

// Raw policy scores at every (query, stage) of a trace, for knob sweeps.
void score_batch(const Policy& policy, const float* feats, const uint32_t* work,
                 size_t n_queries, int n_stages, float* scores);

// Calls fn(index, worker_id) for index in [0, n) on `threads` threads.
template <typename Fn>
void parallel_for(size_t n, int threads, Fn&& fn);

}  // namespace bb

#include "bb/parallel.inl"
