// Timed passes on the live search loop, one run at a time.
//
// Python drives the passes (so policies, library references and their order
// can be interleaved in one sequence of passes); this object keeps the search
// memory alive across calls, so no pass times first-touch allocation.
#pragma once

#include <vector>

#include "bb/features.h"
#include "bb/graph.h"
#include "bb/policy.h"
#include "bb/searcher.h"

namespace bb {

struct QueryResult;  // bb/runner.h
struct QueryProbe;
struct StageProbe;

struct TimedRun {
  std::vector<int> schedule;
  const Policy* policy = nullptr;
};

class TimedSearch {
 public:
  // max_list: the largest list size any run will reach.
  TimedSearch(const Graph& graph, size_t k, size_t max_list);

  // One pass: every query once under `run`, single thread, each query timed
  // on its own (the whole run_query, features and model calls included).
  // Queries are visited in order, so a query's data has left the CPU cache by
  // the time it is searched again. Outputs are indexed by query.
  void run_pass(const float* queries, size_t n_queries, const TimedRun& run,
                double* seconds, int32_t* ids, float* dists, int32_t* stop_stage,
                int32_t* final_list, uint32_t* work, int32_t* n_checks);

  // As run_pass, but query i follows schedules[i], so every query can end at a
  // list size of its own (the `overhead` step, task IMP-O). The same run_query,
  // timed the same way; defined in timed_search_each.cpp so run_pass's file is
  // unchanged.
  void run_pass_each(const float* queries, size_t n_queries,
                     const std::vector<std::vector<int>>& schedules, const Policy* policy,
                     double* seconds, int32_t* ids, float* dists, int32_t* stop_stage,
                     int32_t* final_list, uint32_t* work, int32_t* n_checks);

  // One instrumented pass: as run_pass, plus each query's time in features
  // and in policy calls, and its model calls (bb/runner.h: QueryProbe). The
  // extra clocks make it slower, so its times are never the reported ones.
  void run_instrumented_pass(const float* queries, size_t n_queries, const TimedRun& run,
                             double* seconds, double* feature_s, double* policy_s,
                             int32_t* model_calls, int32_t* final_list, uint32_t* work,
                             int32_t* n_checks);

  // One instrumented run of one query with a clock at every checkpoint
  // (bb/runner.h: StageProbe); defined in timed_search_stages.cpp. Its times
  // are never the reported ones. Returns the whole run's seconds.
  double run_instrumented_stages(const float* query, const TimedRun& run, QueryResult& result,
                                 QueryProbe& probe, StageProbe& stages);

 private:
  const Graph& graph_;
  const size_t k_;
  Scratch scratch_;
  Searcher searcher_;
  FeatureExtractor features_;
};

}  // namespace bb
