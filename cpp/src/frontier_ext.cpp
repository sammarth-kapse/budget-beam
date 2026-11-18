#include "bb/frontier_ext.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bb/features.h"
#include "bb/runner.h"

namespace bb {

namespace {

constexpr float kTiny = 1e-6f;  // as in features.cpp

const char* const kNames[kNumExt] = {
    "nonresult_within_5pct", "nonresult_within_20pct", "nonresult_within_50pct",
    "pile_within_10pct",     "pile_within_50pct",      "rank_2k_over_dk",
    "rank_4k_over_dk",
};

// frontier_close (features.cpp) at another band: list entries beyond the top-k
// and pile entries with dist <= limit. Pile entries are never closer than the
// worst result.
size_t outside_topk_within(const Searcher& s, size_t n_top, float limit) {
  size_t count = 0;
  for (const Neighbor& r : s.results()) count += r.dist <= limit;
  count -= std::min(count, n_top);
  if (s.worst() <= limit) count += s.pile().count_within(limit);
  return count;
}

// The distance at 1-based rank `rank` of the list (rank <= list size).
float list_distance_at(const Searcher& s, size_t rank, std::vector<float>& buf) {
  buf.clear();
  for (const Neighbor& r : s.results()) buf.push_back(r.dist);
  std::nth_element(buf.begin(), buf.begin() + (rank - 1), buf.end());
  return buf[rank - 1];
}

}  // namespace

const char* ext_name(int index) { return kNames[index]; }

void frontier_ext(const Searcher& s, float* out, std::vector<float>& buf) {
  const size_t n_top = s.topk_size();
  const float dk = s.topk()[n_top - 1].dist;
  const float scale = std::max(dk, kTiny);
  const auto log1p_count = [](size_t c) { return std::log1p(static_cast<float>(c)); };
  out[kNonResult05] = log1p_count(outside_topk_within(s, n_top, dk * 1.05f));
  out[kNonResult20] = log1p_count(outside_topk_within(s, n_top, dk * 1.2f));
  out[kNonResult50] = log1p_count(outside_topk_within(s, n_top, dk * 1.5f));
  out[kPile10] = log1p_count(s.pile().count_within(dk * 1.1f));
  out[kPile50] = log1p_count(s.pile().count_within(dk * 1.5f));
  const size_t n = s.results().size();
  out[kRank2kOverDk] = list_distance_at(s, std::min(2 * s.k(), n), buf) / scale;
  out[kRank4kOverDk] = list_distance_at(s, std::min(4 * s.k(), n), buf) / scale;
}

void trace_batch_ext(const Graph& graph, const float* queries, size_t n_queries,
                     const std::vector<int>& schedule, size_t k, int threads,
                     float* feats, int32_t* ids, float* dists, uint32_t* work, float* ext) {
  const size_t S = schedule.size();
  const size_t max_list = *std::max_element(schedule.begin(), schedule.end());
  std::vector<Scratch> scratch(std::max(threads, 1), Scratch(graph.n, max_list));
  std::vector<std::vector<float>> bufs(std::max(threads, 1));
  parallel_for(n_queries, threads, [&](size_t i, int w) {
    // run_query's trace path (no policy, every stage), step for step.
    Searcher s(graph, scratch[w], k);
    FeatureExtractor fx;
    s.begin(queries + i * graph.dim, /*keep_pile=*/S > 1);
    fx.reset();
    for (size_t stage = 0; stage < S; ++stage) {
      const size_t row = i * S + stage;
      s.run_stage(static_cast<size_t>(schedule[stage]));
      fx.extract(s, static_cast<int>(stage), schedule[stage], feats + row * kNumFeatures);
      const size_t have = s.topk_size();
      for (size_t j = 0; j < k; ++j) {
        ids[row * k + j] = j < have ? static_cast<int32_t>(s.topk()[j].id()) : -1;
        dists[row * k + j] =
            j < have ? s.topk()[j].dist : std::numeric_limits<float>::infinity();
      }
      work[2 * row] = s.stats().work.ndist;
      work[2 * row + 1] = s.stats().work.nexp;
      frontier_ext(s, ext + row * kNumExt, bufs[w]);
    }
  });
}

}  // namespace bb
