// Counted microbenchmark of the pile (task IMP-O2).
//
// log_pile_ops runs real searches (untimed) and logs every pile operation in
// order: per stage, the widen's take, the entries added during the stage, and
// the limit frontier_close would count within at its checkpoint. replay_pile
// then replays the logs on a fresh pile in a tight loop, with one clock around
// the whole replay and none inside it, so the pile's adds, seals and takes can
// be priced apart without touching the timed search loop.
#pragma once

#include <cstdint>
#include <vector>

#include "bb/graph.h"

namespace bb {

struct PileLog {
  std::vector<uint32_t> query_end;  // per query: end of its stages
  std::vector<uint32_t> take_n;     // per stage: entries its widen asks for
  std::vector<uint32_t> add_end;    // per stage: end of its adds in `keys`
  std::vector<float> count_limit;   // per stage: count_within's limit, < 0: no call
  std::vector<uint64_t> keys;       // every add, in order (order keys)
  std::vector<uint32_t> taken_end;  // per stage: end of its takes in `taken`
  std::vector<uint64_t> taken;      // what each widen took, closest first
};

// Searches each query through its own schedule with no policy and logs its
// pile. The pile is kept as run_query keeps it (only for a schedule of more
// than one stage: the overhead step's resume and plain_pile arms), or always
// (keep_pile_always: v1's own path, which keeps it from the first stage).
void log_pile_ops(const Graph& graph, const float* queries, size_t n_queries,
                  const std::vector<std::vector<int>>& schedules, size_t k,
                  bool keep_pile_always, PileLog& out);

enum class ReplayMode {
  kAdds,        // adds only, no take
  kAddsSeals,   // adds, and take(0) where each widen is: a seal, nothing popped
  kFull,        // adds and the logged takes
  kFullCounts,  // as kFull, plus count_within at every checkpoint that calls it
};

enum class PileKind { kCurrent, kEager };

// Seconds of one replay of every logged query. `checksum` folds every taken
// key and count, so the work cannot be optimised away.
double replay_pile(const PileLog& log, ReplayMode mode, PileKind kind,
                   uint64_t& checksum);

// Whether a kFullCounts replay takes exactly the logged entries, and the
// counts it returns (one per stage, 0 where no count is made).
bool replay_matches_log(const PileLog& log, PileKind kind,
                        std::vector<uint32_t>& counts);

}  // namespace bb
