// run_query and run_query_probed (runner.cpp, probed_query.cpp) on the SSD
// search. One template holds both loops; the timed one (kProbe = false) compiles
// with no clock, as runner.cpp's does.
#include <algorithm>
#include <chrono>
#include <limits>

#include "bb/ssd_runner.h"

namespace bb {

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

void copy_topk(const Searcher& s, int32_t* ids, float* dists) {
  const size_t have = s.topk_size();
  for (size_t i = 0; i < s.k(); ++i) {
    if (ids) ids[i] = i < have ? static_cast<int32_t>(s.topk()[i].id()) : -1;
    if (dists) {
      dists[i] = i < have ? s.topk()[i].dist : std::numeric_limits<float>::infinity();
    }
  }
}

template <bool kProbe>
QueryResult ssd_query(SsdSearcher& searcher, FeatureExtractor& features,
                      const std::vector<int>& schedule, const Policy* policy,
                      const float* query, int32_t* out_ids, float* out_dists,
                      QueryProbe* out) {
  const int n_stages = static_cast<int>(schedule.size());
  QueryResult result;
  float feats[kNumFeatures];
  auto extract = [&](int s) {
    if constexpr (kProbe) {
      const auto t0 = Clock::now();
      features.extract(searcher, s, schedule[s], feats);
      out->feature_s += since(t0);
    } else {
      features.extract(searcher, s, schedule[s], feats);
    }
  };

  searcher.begin(query, /*keep_pile=*/n_stages > 1);
  features.reset();
  int stage = 0;
  while (true) {
    searcher.run_stage(static_cast<size_t>(schedule[stage]));
    if (policy) extract(stage);
    if (stage == n_stages - 1) break;

    int next = stage + 1;
    if (policy) {
      const Checkpoint cp{feats, stage, n_stages, searcher.stats().work.ndist};
      ++result.n_checks;
      Clock::time_point t0;
      if constexpr (kProbe) {
        out->model_calls += policy->model_calls(cp);  // outside the clocks
        t0 = Clock::now();
      }
      const int finish = stage == 0 ? policy->finish_list(cp) : 0;
      if (finish > 0) {
        if constexpr (kProbe) out->policy_s += since(t0);
        if (finish > schedule[stage]) searcher.finish(static_cast<size_t>(finish));
        result.final_list = std::max(finish, schedule[stage]);
        break;
      }
      next = policy->next_stage(cp);
      if constexpr (kProbe) out->policy_s += since(t0);
    }
    if (next == kStop) break;
    // As run_query: skipped checkpoints still run, so features match the traces.
    for (int s = stage + 1; s < next; ++s) {
      searcher.run_stage(static_cast<size_t>(schedule[s]));
      if (policy) extract(s);
    }
    stage = next;
  }
  result.stop_stage = stage;
  if (result.final_list == 0) result.final_list = schedule[stage];
  result.work = searcher.stats().work;
  copy_topk(searcher, out_ids, out_dists);
  return result;
}

}  // namespace

QueryResult run_query_ssd(SsdSearcher& searcher, FeatureExtractor& features,
                          const std::vector<int>& schedule, const Policy* policy,
                          const float* query, int32_t* out_ids, float* out_dists) {
  return ssd_query<false>(searcher, features, schedule, policy, query, out_ids, out_dists,
                          nullptr);
}

QueryResult run_query_ssd_probed(SsdSearcher& searcher, FeatureExtractor& features,
                                 const std::vector<int>& schedule, const Policy* policy,
                                 const float* query, QueryProbe& out) {
  return ssd_query<true>(searcher, features, schedule, policy, query, nullptr, nullptr, &out);
}

}  // namespace bb
