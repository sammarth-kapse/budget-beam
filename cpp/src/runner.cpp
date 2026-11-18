#include "bb/runner.h"

#include <algorithm>
#include <chrono>
#include <limits>

namespace bb {

namespace {

int max_list(const std::vector<int>& schedule) {
  return *std::max_element(schedule.begin(), schedule.end());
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

float scale_of(const float* price_scale, size_t i) {
  return price_scale ? price_scale[i] : 1.f;
}

void record_stage(const Searcher& s, const float* feats, int stage, TraceSink& sink) {
  const size_t k = s.k();
  if (sink.feats) {
    std::copy(feats, feats + kNumFeatures, sink.feats + size_t(stage) * kNumFeatures);
  }
  copy_topk(s, sink.ids ? sink.ids + size_t(stage) * k : nullptr,
            sink.dists ? sink.dists + size_t(stage) * k : nullptr);
  if (sink.work) {
    sink.work[2 * stage] = s.stats().work.ndist;
    sink.work[2 * stage + 1] = s.stats().work.nexp;
  }
}

}  // namespace

QueryResult run_query(Searcher& searcher, FeatureExtractor& features,
                      const std::vector<int>& schedule, const Policy* policy,
                      const float* query, int32_t* out_ids, float* out_dists,
                      TraceSink* sink, float price_scale) {
  const int n_stages = static_cast<int>(schedule.size());
  const bool watch = policy != nullptr || sink != nullptr;
  QueryResult result;
  float feats[kNumFeatures];

  const auto started = std::chrono::steady_clock::now();
  searcher.begin(query, /*keep_pile=*/n_stages > 1);
  features.reset();
  int stage = 0;
  while (true) {
    searcher.run_stage(static_cast<size_t>(schedule[stage]));
    if (watch) features.extract(searcher, stage, schedule[stage], feats);
    if (sink) record_stage(searcher, feats, stage, *sink);
    if (sink && sink->secs) {
      sink->secs[stage] = std::chrono::duration<float>(
          std::chrono::steady_clock::now() - started).count();
    }
    if (stage == n_stages - 1) break;

    int next = stage + 1;
    if (policy) {
      const Checkpoint cp{feats, stage, n_stages, searcher.stats().work.ndist,
                          price_scale};
      ++result.n_checks;
      const int finish = stage == 0 ? policy->finish_list(cp) : 0;
      if (finish > 0) {
        if (finish > schedule[stage]) searcher.finish(static_cast<size_t>(finish));
        result.final_list = std::max(finish, schedule[stage]);
        break;
      }
      next = policy->next_stage(cp);
    }
    if (next == kStop) break;
    // A policy may skip checkpoints. The stages in between still run (the
    // search ends in the same state either way) so features stay identical
    // to the traces the model was trained on; only the policy call is skipped.
    for (int s = stage + 1; s < next; ++s) {
      searcher.run_stage(static_cast<size_t>(schedule[s]));
      if (watch) features.extract(searcher, s, schedule[s], feats);
    }
    stage = next;
  }
  result.stop_stage = stage;
  if (result.final_list == 0) result.final_list = schedule[stage];
  result.work = searcher.stats().work;
  copy_topk(searcher, out_ids, out_dists);
  return result;
}

void trace_batch(const Graph& graph, const float* queries, size_t n_queries,
                 const std::vector<int>& schedule, size_t k, int threads,
                 float* feats, int32_t* ids, float* dists, uint32_t* work,
                 float* secs) {
  const size_t S = schedule.size();
  std::vector<Scratch> scratch(std::max(threads, 1),
                               Scratch(graph.n, max_list(schedule)));
  parallel_for(n_queries, threads, [&](size_t i, int w) {
    Searcher searcher(graph, scratch[w], k);
    FeatureExtractor fx;
    TraceSink sink{feats + i * S * kNumFeatures, ids + i * S * k,
                   dists + i * S * k, work + i * S * 2, secs + i * S};
    run_query(searcher, fx, schedule, nullptr, queries + i * graph.dim, nullptr,
              nullptr, &sink);
  });
}

void search_batch(const Graph& graph, const float* queries, size_t n_queries,
                  const std::vector<int>& schedule, const Policy* policy, size_t k,
                  int threads, int32_t* ids, float* dists, int32_t* stop_stage,
                  int32_t* final_list, uint32_t* work, const float* price_scale) {
  std::vector<Scratch> scratch(std::max(threads, 1),
                               Scratch(graph.n, max_list(schedule)));
  parallel_for(n_queries, threads, [&](size_t i, int w) {
    Searcher searcher(graph, scratch[w], k);
    FeatureExtractor fx;
    const QueryResult r = run_query(searcher, fx, schedule, policy,
                                    queries + i * graph.dim, ids + i * k,
                                    dists + i * k, nullptr, scale_of(price_scale, i));
    stop_stage[i] = r.stop_stage;
    final_list[i] = r.final_list;
    work[2 * i] = r.work.ndist;
    work[2 * i + 1] = r.work.nexp;
  });
}

void replay_batch(const Policy& policy, const float* feats, const uint32_t* work,
                  size_t n_queries, int n_stages, int32_t* stop_stage,
                  const float* price_scale) {
  for (size_t i = 0; i < n_queries; ++i) {
    int stage = 0;
    while (stage < n_stages - 1) {
      const size_t row = i * n_stages + stage;
      const Checkpoint cp{feats + row * kNumFeatures, stage, n_stages, work[2 * row],
                          scale_of(price_scale, i)};
      const int next = policy.next_stage(cp);
      if (next == kStop) break;
      stage = next;
    }
    stop_stage[i] = stage;
  }
}

void model_call_batch(const Policy& policy, const float* feats, const uint32_t* work,
                      size_t n_queries, int n_stages, int32_t* calls,
                      const float* price_scale) {
  for (size_t i = 0; i < n_queries; ++i) {
    int stage = 0, total = 0;
    while (stage < n_stages - 1) {
      const size_t row = i * n_stages + stage;
      const Checkpoint cp{feats + row * kNumFeatures, stage, n_stages, work[2 * row],
                          scale_of(price_scale, i)};
      total += policy.model_calls(cp);
      if (stage == 0 && policy.finish_list(cp) > 0) break;
      const int next = policy.next_stage(cp);
      if (next == kStop) break;
      stage = next;
    }
    calls[i] = total;
  }
}

void score_batch(const Policy& policy, const float* feats, const uint32_t* work,
                 size_t n_queries, int n_stages, float* scores) {
  const int threads = static_cast<int>(std::thread::hardware_concurrency());
  parallel_for(n_queries, threads, [&](size_t i, int) {
    for (int stage = 0; stage < n_stages; ++stage) {
      const size_t row = i * n_stages + stage;
      const Checkpoint cp{feats + row * kNumFeatures, stage, n_stages, work[2 * row]};
      scores[row] = policy.score(cp);
    }
  });
}

}  // namespace bb
