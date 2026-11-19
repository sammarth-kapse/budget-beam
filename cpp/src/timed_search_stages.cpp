// TimedSearch::run_instrumented_stages (task U1). Its own file, so
// timed_search.cpp, and with it run_pass, compiles exactly as before.
#include <chrono>

#include "bb/runner.h"
#include "bb/timed_search.h"

namespace bb {

double TimedSearch::run_instrumented_stages(const float* query, const TimedRun& run,
                                            QueryResult& result, QueryProbe& probe,
                                            StageProbe& stages) {
  using Clock = std::chrono::steady_clock;
  probe = QueryProbe{};
  const auto t0 = Clock::now();
  result = run_query_probed_stages(searcher_, features_, run.schedule, run.policy, query,
                                   probe, stages);
  const std::chrono::duration<double> dt = Clock::now() - t0;
  return dt.count();
}

}  // namespace bb
