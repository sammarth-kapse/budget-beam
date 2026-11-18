#include "bb/pile_bench.h"

#include <algorithm>
#include <chrono>

#include "bb/pile.h"
#include "bb/pile_eager.h"
#include "bb/searcher.h"

namespace bb {

namespace {

constexpr float kFrontierBand = 1.1f;  // features.cpp: frontier_close's band

void log_query(Searcher& s, const Scratch& scratch, const float* query,
               const std::vector<int>& schedule, bool keep_pile, PileLog& out) {
  s.begin(query, keep_pile);
  size_t capacity = 1;  // Searcher::begin's list size
  for (const int list : schedule) {
    capacity = std::max(capacity, static_cast<size_t>(list));
    out.take_n.push_back(static_cast<uint32_t>(capacity - s.results().size()));
    s.run_stage(static_cast<size_t>(list));
    for (const Neighbor& x : scratch.taken) out.taken.push_back(order_key(x));
    out.taken_end.push_back(static_cast<uint32_t>(out.taken.size()));
    const Pile& pile = s.pile();
    out.keys.insert(out.keys.end(), pile.recent(), pile.recent() + pile.n_recent());
    out.add_end.push_back(static_cast<uint32_t>(out.keys.size()));
    const float limit = s.topk()[s.topk_size() - 1].dist * kFrontierBand;
    out.count_limit.push_back(s.worst() <= limit ? limit : -1.f);
  }
  out.query_end.push_back(static_cast<uint32_t>(out.take_n.size()));
}

// One stage's adds. Not inlined, so every mode and both piles run the same
// add loop (inlined, each mode's copy was compiled differently, and the
// difference between modes was the compiler's, not the pile's).
template <class P>
__attribute__((noinline)) void add_batch(P& pile, const uint64_t* begin,
                                         const uint64_t* end) {
  for (const uint64_t* k = begin; k != end; ++k) pile.add(from_order_key(*k));
}

// One pass over every logged query on one pile, as a search reuses its
// scratch pile. `taken` and `counts`, when given, receive what it returned.
template <class P, ReplayMode M>
uint64_t replay(const PileLog& log, P& pile, std::vector<Neighbor>& out,
                std::vector<uint64_t>* taken, std::vector<uint32_t>* counts) {
  uint64_t sum = 0;
  size_t stage = 0, key = 0;
  for (const uint32_t end : log.query_end) {
    pile.clear();
    for (; stage < end; ++stage) {
      if (M == ReplayMode::kAddsSeals) {
        pile.take(0, out);
      } else if (M != ReplayMode::kAdds) {
        pile.take(log.take_n[stage], out);
        sum += out.size();
        if (!out.empty()) sum ^= order_key(out.back());
        if (taken) {
          for (const Neighbor& x : out) taken->push_back(order_key(x));
        }
      }
      add_batch(pile, log.keys.data() + key, log.keys.data() + log.add_end[stage]);
      key = log.add_end[stage];
      if (M == ReplayMode::kFullCounts) {
        const float limit = log.count_limit[stage];
        const size_t c = limit >= 0 ? pile.count_within(limit) : 0;
        sum += c;
        if (counts) counts->push_back(static_cast<uint32_t>(c));
      }
    }
  }
  return sum;
}

template <class P, ReplayMode M>
double timed(const PileLog& log, uint64_t& checksum) {
  P pile;
  std::vector<Neighbor> out;
  const auto t0 = std::chrono::steady_clock::now();
  checksum = replay<P, M>(log, pile, out, nullptr, nullptr);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

template <class P>
double timed_mode(const PileLog& log, ReplayMode mode, uint64_t& checksum) {
  switch (mode) {
    case ReplayMode::kAdds: return timed<P, ReplayMode::kAdds>(log, checksum);
    case ReplayMode::kAddsSeals: return timed<P, ReplayMode::kAddsSeals>(log, checksum);
    case ReplayMode::kFull: return timed<P, ReplayMode::kFull>(log, checksum);
    case ReplayMode::kFullCounts: return timed<P, ReplayMode::kFullCounts>(log, checksum);
  }
  return 0;
}

template <class P>
bool matches(const PileLog& log, std::vector<uint32_t>& counts) {
  P pile;
  std::vector<Neighbor> out;
  std::vector<uint64_t> taken;
  counts.clear();
  replay<P, ReplayMode::kFullCounts>(log, pile, out, &taken, &counts);
  return taken == log.taken;
}

}  // namespace

void log_pile_ops(const Graph& graph, const float* queries, size_t n_queries,
                  const std::vector<std::vector<int>>& schedules, size_t k,
                  bool keep_pile_always, PileLog& out) {
  size_t max_list = 1;
  for (const auto& s : schedules) {
    max_list = std::max(max_list, static_cast<size_t>(*std::max_element(s.begin(), s.end())));
  }
  Scratch scratch(graph.n, max_list);
  Searcher searcher(graph, scratch, k);
  out = PileLog{};
  for (size_t i = 0; i < n_queries; ++i) {
    const bool keep = keep_pile_always || schedules[i].size() > 1;  // as run_query
    log_query(searcher, scratch, queries + i * graph.dim, schedules[i], keep, out);
  }
}

double replay_pile(const PileLog& log, ReplayMode mode, PileKind kind,
                   uint64_t& checksum) {
  return kind == PileKind::kEager ? timed_mode<EagerPile>(log, mode, checksum)
                                  : timed_mode<Pile>(log, mode, checksum);
}

bool replay_matches_log(const PileLog& log, PileKind kind,
                        std::vector<uint32_t>& counts) {
  return kind == PileKind::kEager ? matches<EagerPile>(log, counts)
                                  : matches<Pile>(log, counts);
}

}  // namespace bb
