#include "bb/list_curves.h"

#include <algorithm>

#include "bb/runner.h"

namespace bb {

void curves_from_steps(const StepLog& log, size_t k, size_t max_list, uint32_t* ndist,
                       uint32_t* nexp, uint8_t* hits) {
  // The node expanded at step t is the closest unexpanded node scored so far,
  // so every scored node closer than it has been expanded already: its rank
  // among all scored nodes is one more than the expanded nodes closer than it.
  // A search at list size L takes that step only if the rank is at most L.
  std::vector<Neighbor> done;  // expanded nodes, in the order `closer`
  done.reserve(log.expanded.size());
  size_t list = k;  // smallest list size whose stopping step is not known yet
  const auto stop_before = [&](size_t below, size_t t) {
    for (; list < below && list <= max_list; ++list) {
      ndist[list] = log.ndist[t];
      nexp[list] = static_cast<uint32_t>(t);
      hits[list] = log.hits[t];
    }
  };
  for (size_t t = 0; t < log.expanded.size(); ++t) {
    const Neighbor& next = log.expanded[t];
    const auto at = std::lower_bound(done.begin(), done.end(), next, closer);
    stop_before(1 + static_cast<size_t>(at - done.begin()), t);
    done.insert(at, next);
  }
  stop_before(max_list + 1, log.expanded.size());
}

void list_curves(const Graph& graph, const float* queries, const float* limits,
                 size_t n_queries, size_t k, size_t max_list, int threads,
                 uint32_t* ndist, uint32_t* nexp, uint8_t* hits) {
  const size_t width = max_list + 1;
  const size_t workers = static_cast<size_t>(std::max(threads, 1));
  std::vector<Scratch> scratch(workers, Scratch(graph.n, max_list));
  std::vector<StepLog> logs(workers);
  parallel_for(n_queries, threads, [&](size_t i, int w) {
    Searcher searcher(graph, scratch[w], k);
    StepLog& log = logs[w];
    log.clear();
    log.limit = limits[i];
    searcher.record_steps(&log);
    searcher.begin(queries + i * graph.dim, /*keep_pile=*/false);
    searcher.run_stage(max_list);
    curves_from_steps(log, k, max_list, ndist + i * width, nexp + i * width,
                      hits + i * width);
  });
}

}  // namespace bb
