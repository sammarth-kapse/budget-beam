// One query's search walk for the app's Live Search (round 2, Step 2).
//
// walk_query runs one query through `run_query` exactly as `search_batch` does
// (same searcher, schedule, policy and price scale; the timed loop is not
// involved) with a StepLog attached, so every expansion is recorded with its
// distance, the distances computed so far and the top-k hits so far. It also
// says which stage made each expansion. Logging only reads the searcher's state.
#pragma once

#include <cstdint>
#include <vector>

#include "bb/graph.h"
#include "bb/policy.h"
#include "bb/runner.h"
#include "bb/searcher.h"

namespace bb {

constexpr int32_t kFinishStage = -1;  // made by a one-shot finish (Policy::finish_list)
constexpr int32_t kNotRun = -1;       // a stage the search never reached

struct Walk {
  QueryResult result;
  std::vector<int32_t> ids;   // the final top-k, as search_batch returns it
  std::vector<float> dists;
  StepLog log;                // entry 0 is the state before the first expansion
  // stage[t]: schedule index of the stage whose run expanded log.expanded[t],
  // or kFinishStage.
  std::vector<int32_t> stage;
  // stage_end[s]: expansions done when stage s converged; kNotRun after the stop.
  // Stages a policy skips still run (run_query) and get their own end.
  std::vector<int32_t> stage_end;
};

// `limit` is the hit threshold (metrics.recall_limit of the exact k-th distance).
// Throws std::logic_error if the step log disagrees with the search's own work
// at a checkpoint (it never should: the order property).
Walk walk_query(const Graph& graph, const float* query, const std::vector<int>& schedule,
                const Policy* policy, size_t k, float limit, float price_scale = 1.f);

}  // namespace bb
