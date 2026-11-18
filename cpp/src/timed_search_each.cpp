// TimedSearch::run_pass with a schedule per query (task IMP-O). Its own file, so
// timed_search.cpp, and with it run_pass, compiles exactly as before.
#include <chrono>

#include "bb/runner.h"
#include "bb/timed_search.h"

namespace bb {

void TimedSearch::run_pass_each(const float* queries, size_t n_queries,
                                const std::vector<std::vector<int>>& schedules,
                                const Policy* policy, double* seconds, int32_t* ids,
                                float* dists, int32_t* stop_stage, int32_t* final_list,
                                uint32_t* work, int32_t* n_checks) {
  using Clock = std::chrono::steady_clock;
  for (size_t i = 0; i < n_queries; ++i) {
    const auto t0 = Clock::now();
    const QueryResult r = run_query(searcher_, features_, schedules[i], policy,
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

}  // namespace bb
