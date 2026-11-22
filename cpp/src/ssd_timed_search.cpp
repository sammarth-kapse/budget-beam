// TimedSearch's passes (timed_search.cpp) on the SSD search, task K1-a.
#include <chrono>

#include "bb/ssd_timed_search.h"

namespace bb {

Graph SsdTimedSearch::without_adjacency(const Graph& graph) {
  Graph view = graph;
  view.adj = nullptr;  // the SSD search must never read the in-RAM adjacency
  return view;
}

SsdTimedSearch::SsdTimedSearch(const Graph& graph, const std::string& path, size_t k,
                               size_t max_list, size_t block)
    : graph_(without_adjacency(graph)),
      k_(k),
      layout_{graph.dim, graph.degree, block},
      reader_(path, block, layout_.stride()),
      scratch_(graph.n, max_list),
      searcher_(graph_, scratch_, k, reader_, layout_) {}

void SsdTimedSearch::run_pass(const float* queries, size_t n_queries, const TimedRun& run,
                              double* seconds, int32_t* ids, float* dists,
                              int32_t* stop_stage, int32_t* final_list, uint32_t* work,
                              int32_t* n_checks) {
  using Clock = std::chrono::steady_clock;
  for (size_t i = 0; i < n_queries; ++i) {
    const auto t0 = Clock::now();
    const QueryResult r = run_query_ssd(searcher_, features_, run.schedule, run.policy,
                                        queries + i * graph_.dim, ids + i * k_, dists + i * k_);
    const std::chrono::duration<double> dt = Clock::now() - t0;
    seconds[i] = dt.count();
    stop_stage[i] = r.stop_stage;
    final_list[i] = r.final_list;
    n_checks[i] = r.n_checks;
    work[2 * i] = r.work.ndist;
    work[2 * i + 1] = r.work.nexp;
  }
}

void SsdTimedSearch::run_instrumented_pass(const float* queries, size_t n_queries,
                                           const TimedRun& run, double* seconds,
                                           double* feature_s, double* policy_s,
                                           int32_t* model_calls, int32_t* final_list,
                                           uint32_t* work, int32_t* n_checks) {
  using Clock = std::chrono::steady_clock;
  for (size_t i = 0; i < n_queries; ++i) {
    QueryProbe probe;
    const auto t0 = Clock::now();
    const QueryResult r = run_query_ssd_probed(searcher_, features_, run.schedule, run.policy,
                                               queries + i * graph_.dim, probe);
    const std::chrono::duration<double> dt = Clock::now() - t0;
    seconds[i] = dt.count();
    feature_s[i] = probe.feature_s;
    policy_s[i] = probe.policy_s;
    model_calls[i] = probe.model_calls;
    final_list[i] = r.final_list;
    n_checks[i] = r.n_checks;
    work[2 * i] = r.work.ndist;
    work[2 * i + 1] = r.work.nexp;
  }
}

}  // namespace bb
