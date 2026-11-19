// run_query with clocks around features and policy calls, for instrumented
// passes. It is a copy of the loop in runner.cpp, kept in its own file so the
// timed path compiles exactly as before; tests/test_overhead.py checks that
// both loops stop at the same list size with the same work and policy calls.
// The per-checkpoint clocks (StageProbe, task U1) are compiled in only for
// run_query_probed_stages: run_query_probed's loop has none of them.
#include <algorithm>
#include <chrono>

#include "bb/runner.h"

namespace bb {

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

template <bool kStages>
QueryResult probed(Searcher& searcher, FeatureExtractor& features,
                   const std::vector<int>& schedule, const Policy* policy,
                   const float* query, QueryProbe& out, StageProbe* stages) {
  const auto start = Clock::now();
  const int n_stages = static_cast<int>(schedule.size());
  QueryResult result;
  float feats[kNumFeatures];
  auto mark = [&](int s) {
    if constexpr (kStages) {
      stages->stage.push_back(s);
      stages->seconds.push_back(since(start));
      stages->work.push_back(searcher.stats().work);
    }
  };

  searcher.begin(query, /*keep_pile=*/n_stages > 1);
  features.reset();
  int stage = 0;
  while (true) {
    searcher.run_stage(static_cast<size_t>(schedule[stage]));
    if (policy) {
      const auto t0 = Clock::now();
      features.extract(searcher, stage, schedule[stage], feats);
      out.feature_s += since(t0);
    }
    if (stage == n_stages - 1) {
      mark(stage);
      break;
    }

    int next = stage + 1;
    if (policy) {
      const Checkpoint cp{feats, stage, n_stages, searcher.stats().work.ndist};
      ++result.n_checks;
      out.model_calls += policy->model_calls(cp);  // outside the clocks
      const auto t0 = Clock::now();
      const int finish = stage == 0 ? policy->finish_list(cp) : 0;
      if (finish > 0) {
        out.policy_s += since(t0);
        mark(stage);
        if (finish > schedule[stage]) searcher.finish(static_cast<size_t>(finish));
        result.final_list = std::max(finish, schedule[stage]);
        break;
      }
      next = policy->next_stage(cp);
      out.policy_s += since(t0);
    }
    mark(stage);
    if (next == kStop) break;
    for (int s = stage + 1; s < next; ++s) {
      searcher.run_stage(static_cast<size_t>(schedule[s]));
      if (policy) {
        const auto t0 = Clock::now();
        features.extract(searcher, s, schedule[s], feats);
        out.feature_s += since(t0);
      }
      mark(s);
    }
    stage = next;
  }
  result.stop_stage = stage;
  if (result.final_list == 0) result.final_list = schedule[stage];
  result.work = searcher.stats().work;
  return result;
}

}  // namespace

QueryResult run_query_probed(Searcher& searcher, FeatureExtractor& features,
                             const std::vector<int>& schedule, const Policy* policy,
                             const float* query, QueryProbe& out) {
  return probed<false>(searcher, features, schedule, policy, query, out, nullptr);
}

QueryResult run_query_probed_stages(Searcher& searcher, FeatureExtractor& features,
                                    const std::vector<int>& schedule, const Policy* policy,
                                    const float* query, QueryProbe& out, StageProbe& stages) {
  stages = StageProbe{};
  return probed<true>(searcher, features, schedule, policy, query, out, &stages);
}

}  // namespace bb
