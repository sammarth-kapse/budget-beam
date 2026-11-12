#include "bb/searcher.h"

#include <algorithm>
#include <cassert>

#include "bb/distance.h"

namespace bb {

namespace {
bool closer(const Neighbor& a, const Neighbor& b) { return a.dist < b.dist; }
}  // namespace

Scratch::Scratch(size_t n_nodes, size_t max_list)
    : visited(n_nodes, 0), beam(max_list + 1) {
  pile.reserve(4096);
}

Searcher::Searcher(const Graph& graph, Scratch& scratch, size_t k)
    : graph_(graph), scratch_(scratch), k_(k), beam_(scratch.beam.data()) {
  assert(k <= kMaxK);
}

float Searcher::score(NodeId v) {
  const float d = l2sq(query_, graph_.vec(v), graph_.dim);
  ++stats_.work.ndist;
  if (stats_.first_n < kFirstWindow) {
    ++stats_.first_n;
    stats_.first_sum += d;
    stats_.first_min = std::min(stats_.first_min, d);
  }
  return d;
}

// Greedy walk through the HNSW upper layers down to a base-layer entry node.
NodeId Searcher::descend() {
  NodeId cur = graph_.entry;
  if (graph_.max_level == 0) return cur;
  float best = l2sq(query_, graph_.vec(cur), graph_.dim);
  ++stats_.work.ndist;
  for (int level = graph_.max_level; level >= 1; --level) {
    bool moved = true;
    while (moved) {
      moved = false;
      const int32_t* nb = graph_.up_nbrs(cur, level);
      for (size_t j = 0; j < graph_.up_m && nb[j] >= 0; ++j) {
        const float d = l2sq(query_, graph_.vec(nb[j]), graph_.dim);
        ++stats_.work.ndist;
        if (d < best) {
          best = d;
          cur = static_cast<NodeId>(nb[j]);
          moved = true;
        }
      }
    }
  }
  return cur;
}

void Searcher::begin(const float* query, bool keep_pile) {
  query_ = query;
  keep_pile_ = keep_pile;
  stats_ = SearchStats{};
  scratch_.pile.clear();
  if (++scratch_.epoch == 0) {  // stamp wrapped around: clear and restart
    std::fill(scratch_.visited.begin(), scratch_.visited.end(), 0);
    scratch_.epoch = 1;
  }
  const NodeId start = descend();
  scratch_.visited[start] = scratch_.epoch;
  beam_[0] = Neighbor{score(start), start};
  size_ = 1;
  capacity_ = 1;
  cursor_ = 0;
}

// Grows the beam to list_size with the closest pile entries. Every pile entry
// is at least as far as the beam's worst node, so they append in sorted order.
void Searcher::widen(size_t list_size) {
  assert(list_size + 1 <= scratch_.beam.size());
  capacity_ = std::max(capacity_, list_size);
  auto& pile = scratch_.pile;
  const size_t take = std::min(capacity_ - size_, pile.size());
  if (take == 0) return;
  std::nth_element(pile.begin(), pile.begin() + (take - 1), pile.end(), closer);
  std::sort(pile.begin(), pile.begin() + take, closer);
  for (size_t i = 0; i < take; ++i) {
    if (cursor_ == size_ && pile[i].expanded()) ++cursor_;
    beam_[size_++] = pile[i];
  }
  pile.erase(pile.begin(), pile.begin() + take);
}

// Offers a freshly scored node to the beam; overflow goes to the pile.
void Searcher::offer(float dist, NodeId v) {
  const Neighbor cand{dist, v};
  const bool full = size_ == capacity_;
  if (full && dist >= beam_[size_ - 1].dist) {
    if (keep_pile_) scratch_.pile.push_back(cand);
    return;
  }
  if (full) {
    if (keep_pile_) scratch_.pile.push_back(beam_[size_ - 1]);
    --size_;
  }
  const size_t pos = std::upper_bound(beam_, beam_ + size_, cand, closer) - beam_;
  std::copy_backward(beam_ + pos, beam_ + size_, beam_ + size_ + 1);
  beam_[pos] = cand;
  ++size_;
  if (pos < cursor_) cursor_ = pos;
  if (cursor_ > size_) cursor_ = size_;
  if (pos < k_) {
    ++stats_.stage_topk_inserts;
    stats_.last_topk_change = stats_.work.ndist;
  }
}

void Searcher::expand(NodeId u) {
  ++stats_.work.nexp;
  if (expansions_) expansions_->push_back(u);
  const int32_t* nb = graph_.nbrs(u);
  for (size_t j = 0; j < graph_.degree && nb[j] >= 0; ++j) {
    __builtin_prefetch(graph_.vec(nb[j]));
  }
  for (size_t j = 0; j < graph_.degree && nb[j] >= 0; ++j) {
    const NodeId v = static_cast<NodeId>(nb[j]);
    if (scratch_.visited[v] == scratch_.epoch) continue;
    scratch_.visited[v] = scratch_.epoch;
    offer(score(v), v);
  }
}

void Searcher::run_stage(size_t list_size) {
  stats_.stage_topk_inserts = 0;
  widen(list_size);
  while (cursor_ < size_) {
    const NodeId u = beam_[cursor_].id();
    beam_[cursor_].tagged |= kExpandedBit;
    // Advance past expanded entries before inserting: offer() may pull the
    // cursor back if a closer unexpanded node arrives.
    while (cursor_ < size_ && beam_[cursor_].expanded()) ++cursor_;
    expand(u);
  }
}

}  // namespace bb
