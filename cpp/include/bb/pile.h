// Scored nodes outside the results, kept so a wider list can take the closest
// of them back without scanning them all.
//
// Entries added since the last take() form an open batch, whose closest entry
// is kept as entries are added. take() closes the batch into a run of its own
// slice of one array and pops the closest entries across the runs, merging
// them by their tops (a run's closest entry). A run is made a min-heap (closest
// on top) only when the merge first takes from it (IMP-O2, DECISIONS 66): a run
// no widen reaches is never sorted at all. Before IMP-O2 every take() made the
// open batch a heap, reached or not (bb/pile_eager.h keeps that pile as the
// reference). count_within() walks each heap from its top, stopping where
// entries get too far, scans each run not yet a heap, and skips a run whose top
// is beyond the limit. Entries are stored as their order keys (common.h), so
// every comparison is the strict order `closer`, and what is taken and counted
// does not depend on the layout: it equals the pre-IMP-O2 pile's, entry for
// entry and in the same order (tests/test_pile.py).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "bb/common.h"

namespace bb {

class Pile {
 public:
  void clear();
  // Inlined into Searcher::offer, as the pre-IMP-O2 add was.
  __attribute__((always_inline)) void add(Neighbor x) {
    const uint64_t key = order_key(x);
    items_.push_back(key);
    open_min_ = std::min(open_min_, key);
  }

  // Closes the open batch, then moves the `n` closest entries (all of them if
  // fewer) into `out`, closest first. `out` is cleared first.
  void take(size_t n, std::vector<Neighbor>& out);

  // Number of entries with dist <= limit.
  size_t count_within(float limit) const;

  // Entries held (in runs or the open batch).
  size_t size() const;

  // Entries added since the last take(), in the order added. Read only by the
  // pile microbenchmark's logger (bb/pile_bench.h), never by a search.
  const uint64_t* recent() const { return items_.data() + open_; }
  size_t n_recent() const { return items_.size() - open_; }

 private:
  static constexpr uint64_t kNone = ~uint64_t{0};  // above every order key
  struct Run {
    uint32_t begin, end;
    uint64_t top;  // its closest entry; items_[begin] once it is a heap
    bool heap;
  };
  void close_batch();

  std::vector<uint64_t> items_;  // order keys: runs' slices, then the open batch
  std::vector<Run> runs_;
  size_t open_ = 0;          // items_[open_, end) is the open batch
  uint64_t open_min_ = kNone;  // its closest entry
  std::vector<uint32_t> order_;          // take(): heap of runs by their top
  mutable std::vector<uint32_t> stack_;  // count_within(): heap slots to visit
};

}  // namespace bb
