#include "bb/walk.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "bb/features.h"
#include "bb/list_curves.h"

namespace bb {

namespace {

constexpr uint32_t kUnrecorded = std::numeric_limits<uint32_t>::max();

void require(bool ok, const std::string& what) {
  if (!ok) throw std::logic_error("walk: " + what);
}

}  // namespace

Walk walk_query(const Graph& graph, const float* query, const std::vector<int>& schedule,
                const Policy* policy, size_t k, float limit, float price_scale) {
  const size_t n_stages = schedule.size();
  Scratch scratch(graph.n, *std::max_element(schedule.begin(), schedule.end()));
  Searcher searcher(graph, scratch, k);
  FeatureExtractor features;
  Walk walk;
  walk.ids.resize(k);
  walk.dists.resize(k);
  walk.log.limit = limit;
  searcher.record_steps(&walk.log);
  // The sink records the work at every checkpoint the runner reports; a stage a
  // policy skips is not reported and keeps kUnrecorded.
  std::vector<uint32_t> work(2 * n_stages, kUnrecorded);
  TraceSink sink;
  sink.work = work.data();
  walk.result = run_query(searcher, features, schedule, policy, query, walk.ids.data(),
                          walk.dists.data(), &sink, price_scale);
  searcher.record_steps(nullptr);

  const StepLog& log = walk.log;
  const size_t steps = log.expanded.size();
  require(steps == walk.result.work.nexp && log.ndist.size() == steps + 1 &&
              log.ndist.back() == walk.result.work.ndist,
          "the step log does not end at the search's work");

  // Where a plain search at each list size stops in this log (bb/list_curves.h).
  // By the order property stage s of a staged search ends exactly there.
  const int stop = walk.result.stop_stage;
  const size_t max_list = static_cast<size_t>(walk.result.final_list);
  std::vector<uint32_t> ndist(max_list + 1), nexp(max_list + 1);
  std::vector<uint8_t> hits(max_list + 1);
  curves_from_steps(log, k, max_list, ndist.data(), nexp.data(), hits.data());

  walk.stage_end.assign(n_stages, kNotRun);
  for (int s = 0; s <= stop; ++s) {
    const uint32_t end = nexp[static_cast<size_t>(schedule[s])];
    if (work[2 * s + 1] != kUnrecorded) {
      require(work[2 * s + 1] == end && work[2 * s] == log.ndist[end],
              "stage " + std::to_string(s) + " ends elsewhere than the step log says");
    }
    walk.stage_end[s] = static_cast<int32_t>(end);
  }
  const bool finished = walk.result.final_list > schedule[stop];
  require(finished || static_cast<size_t>(walk.stage_end[stop]) == steps,
          "the stop stage does not end the search");

  walk.stage.assign(steps, kFinishStage);
  size_t t = 0;
  for (int s = 0; s <= stop; ++s) {
    for (; t < static_cast<size_t>(walk.stage_end[s]); ++t) walk.stage[t] = s;
  }
  return walk;
}

}  // namespace bb
