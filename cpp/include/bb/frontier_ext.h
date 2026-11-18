// A wider view of the frontier at a checkpoint (task IMP-C2, the ablate step's
// frontier_plus row): seven values read from the searcher's results and pile.
//
// Offline only. Nothing here is called by run_query, the timed loop or the
// server, and FeatureExtractor's 21 features do not change. The values are
// read, never written: the searcher, its results and its pile are left as
// they were, so a trace with them makes the same search as one without.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bb/graph.h"
#include "bb/searcher.h"

namespace bb {

enum FrontierExt : int {
  kNonResult05 = 0,  // log1p(scored nodes outside the top-k within 5% of Dk)
  kNonResult20,      // ... within 20%
  kNonResult50,      // ... within 50%
  kPile10,           // log1p(pile entries within 10% of Dk)
  kPile50,           // ... within 50%
  kRank2kOverDk,     // distance at rank min(2k, n) of the list over Dk
  kRank4kOverDk,     // distance at rank min(4k, n) of the list over Dk
  kNumExt
};

const char* ext_name(int index);

// Fills out[0..kNumExt) after a stage. "Outside the top-k" is frontier_close's
// meaning (features.h): list entries beyond the top-k plus pile entries. n is
// the number of entries in the list (its size L once it is full). `buf` is
// scratch for the rank selection.
void frontier_ext(const Searcher& searcher, float* out, std::vector<float>& buf);

// trace_batch (bb/runner.h) with the extra values: the same stages, features,
// top-k and work per query, and `ext` (n_queries, n_stages, kNumExt). No clock
// runs, so it records no seconds.
void trace_batch_ext(const Graph& graph, const float* queries, size_t n_queries,
                     const std::vector<int>& schedule, size_t k, int threads,
                     float* feats, int32_t* ids, float* dists, uint32_t* work, float* ext);

}  // namespace bb
