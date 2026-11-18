// Scored nodes outside the results, kept so a wider list can take the closest
// of them back without scanning them all.
//
// Entries added since the last checkpoint form an open batch. A checkpoint
// seals it into a run: a min-heap (closest on top) over its own slice of one
// array. take() pops the closest entries across the runs, and count_within()
// walks each run from its top, stopping where entries get too far. So a
// checkpoint costs about the entries added since the previous one plus those
// it takes or counts, not every entry scored so far. Entries are stored as
// their order keys (common.h), so every comparison is the strict order
// `closer` and what is taken does not depend on the layout.
#pragma once

#include <cstdint>
#include <vector>

#include "bb/common.h"

namespace bb {

class Pile {
 public:
  void clear();
  void add(Neighbor x) { items_.push_back(order_key(x)); }

  // Seals the open batch, then moves the `n` closest entries (all of them if
  // fewer) into `out`, closest first. `out` is cleared first.
  void take(size_t n, std::vector<Neighbor>& out);

  // Number of entries with dist <= limit.
  size_t count_within(float limit) const;

  // Entries held (sealed or not).
  size_t size() const;

  // Entries added since the last take(), in the order added. Read only by the
  // pile microbenchmark's logger (bb/pile_bench.h), never by a search.
  const uint64_t* recent() const { return items_.data() + open_; }
  size_t n_recent() const { return items_.size() - open_; }

 private:
  struct Run {
    uint32_t begin, end;
  };
  void seal();

  std::vector<uint64_t> items_;  // order keys: runs' slices, then the open batch
  std::vector<Run> runs_;
  size_t open_ = 0;  // items_[open_, end) is the open batch
  std::vector<uint32_t> order_;          // take(): heap of runs by their top
  mutable std::vector<uint32_t> stack_;  // count_within(): heap slots to visit
};

}  // namespace bb
