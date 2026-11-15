#include "bb/searcher.h"

#include <algorithm>
#include <cassert>

#include "bb/distance.h"

namespace bb {

namespace {
// Every comparison uses the strict order `closer` (common.h).
bool farther(const Neighbor& a, const Neighbor& b) { return closer(b, a); }

// std heaps put the element that compares "largest" on top.
void push_max(std::vector<Neighbor>& heap, Neighbor x) {
  heap.push_back(x);
  std::push_heap(heap.begin(), heap.end(), closer);
}
Neighbor pop_max(std::vector<Neighbor>& heap) {
  std::pop_heap(heap.begin(), heap.end(), closer);
  const Neighbor x = heap.back();
  heap.pop_back();
  return x;
}
void push_min(std::vector<Neighbor>& heap, Neighbor x) {
  heap.push_back(x);
  std::push_heap(heap.begin(), heap.end(), farther);
}
Neighbor pop_min(std::vector<Neighbor>& heap) {
  std::pop_heap(heap.begin(), heap.end(), farther);
  const Neighbor x = heap.back();
  heap.pop_back();
  return x;
}
}  // namespace

Scratch::Scratch(size_t n_nodes, size_t max_list)
    : visited(n_nodes, 0), expanded(n_nodes, 0) {
  results.reserve(max_list + 1);
  candidates.reserve(4096);
  pile.reserve(4096);
}

Searcher::Searcher(const Graph& graph, Scratch& scratch, size_t k)
    : graph_(graph), scratch_(scratch), k_(k) {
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
  scratch_.results.clear();
  scratch_.candidates.clear();
  scratch_.pile.clear();
  topk_n_ = 0;
  capacity_ = 1;
  if (++scratch_.epoch == 0) {  // stamp wrapped around: clear and restart
    std::fill(scratch_.visited.begin(), scratch_.visited.end(), 0);
    std::fill(scratch_.expanded.begin(), scratch_.expanded.end(), 0);
    scratch_.epoch = 1;
  }
  const NodeId start = descend();
  scratch_.visited[start] = scratch_.epoch;
  offer(score(start), start);
  stats_.stage_topk_inserts = 0;
  if (steps_) log_step(nullptr);
}

void Searcher::log_step(const Neighbor* expanded) {
  if (expanded) steps_->expanded.push_back(*expanded);
  uint8_t hits = 0;
  for (size_t i = 0; i < topk_n_; ++i) hits += topk_[i].dist <= steps_->limit;
  steps_->ndist.push_back(stats_.work.ndist);
  steps_->hits.push_back(hits);
}

// Keeps the k closest nodes in a small sorted array for cheap checkpoints.
void Searcher::note_topk(float dist, NodeId v) {
  const Neighbor cand{dist, v};
  if (topk_n_ == k_ && !closer(cand, topk_[k_ - 1])) return;
  size_t pos = topk_n_ < k_ ? topk_n_++ : k_ - 1;
  for (; pos > 0 && closer(cand, topk_[pos - 1]); --pos) topk_[pos] = topk_[pos - 1];
  topk_[pos] = cand;
  ++stats_.stage_topk_inserts;
  stats_.last_topk_change = stats_.work.ndist;
}

// Offers a freshly scored node to the results; overflow goes to the pile.
void Searcher::offer(float dist, NodeId v) {
  auto& results = scratch_.results;
  const Neighbor cand{dist, v};
  if (results.size() >= capacity_ && !closer(cand, results.front())) {
    if (keep_pile_) scratch_.pile.push_back(cand);
    return;
  }
  push_min(scratch_.candidates, cand);
  push_max(results, cand);
  if (results.size() > capacity_) {
    // The evicted node may still sit in `candidates`; it is farther than every
    // result, so the stage ends before it is reached.
    const Neighbor evicted = pop_max(results);
    if (keep_pile_) scratch_.pile.push_back(evicted);
  }
  note_topk(dist, v);
}

// Raises the list size and refills the results with the closest pile entries.
void Searcher::widen(size_t list_size) {
  capacity_ = std::max(capacity_, list_size);
  auto& pile = scratch_.pile;
  const size_t n = pile.size();
  const size_t take = std::min(capacity_ - scratch_.results.size(), n);
  if (take == 0) return;
  std::nth_element(pile.begin(), pile.begin() + (take - 1), pile.end(), closer);
  for (size_t i = 0; i < take; ++i) {
    push_max(scratch_.results, pile[i]);
    if (scratch_.expanded[pile[i].id()] != scratch_.epoch) {
      push_min(scratch_.candidates, pile[i]);  // duplicates are skipped on pop
    }
  }
  // Drop the first `take` entries by moving the tail over them.
  const size_t tail = std::min(take, n - take);
  std::copy(pile.end() - tail, pile.end(), pile.begin());
  pile.resize(n - take);
}

void Searcher::expand(NodeId u) {
  ++stats_.work.nexp;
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
  auto& candidates = scratch_.candidates;
  while (!candidates.empty()) {
    const Neighbor next = candidates.front();
    if (scratch_.results.size() >= capacity_ && closer(scratch_.results.front(), next)) break;
    pop_min(candidates);
    if (scratch_.expanded[next.id()] == scratch_.epoch) continue;
    scratch_.expanded[next.id()] = scratch_.epoch;
    expand(next.id());
    if (steps_) log_step(&next);
  }
}

void Searcher::finish(size_t list_size) {
  keep_pile_ = false;
  run_stage(list_size);
}

}  // namespace bb
