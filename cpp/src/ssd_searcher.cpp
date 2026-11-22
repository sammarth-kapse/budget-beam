#include "bb/ssd_searcher.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace bb {

namespace {
// The heap operations of searcher.cpp (file-local there), with the same order.
struct Farther {
  bool operator()(const Neighbor& a, const Neighbor& b) const { return closer(b, a); }
};
Neighbor pop_min(std::vector<Neighbor>& heap) {
  std::pop_heap(heap.begin(), heap.end(), Farther{});
  const Neighbor x = heap.back();
  heap.pop_back();
  return x;
}
constexpr size_t kPrefetchAhead = 3;  // as searcher.cpp
}  // namespace

SsdSearcher::SsdSearcher(const Graph& graph, Scratch& scratch, size_t k, SsdReader& reader,
                         NodeLayout layout)
    : Searcher(graph, scratch, k), reader_(reader), layout_(layout) {
  if (graph.max_level != 0) {
    throw std::invalid_argument("the SSD search needs a single-layer graph (max_level 0)");
  }
  if (graph.adj != nullptr) {
    throw std::invalid_argument("the SSD search's graph view must not hold an adjacency");
  }
  if (layout.dim != graph.dim || layout.degree != graph.degree) {
    throw std::invalid_argument("the node layout does not match the graph");
  }
  if (reader.file_bytes() != graph.n * layout.stride()) {
    throw std::invalid_argument("the node file holds " + std::to_string(reader.file_bytes()) +
                                " bytes, the graph needs " +
                                std::to_string(graph.n * layout.stride()));
  }
}

const void* SsdSearcher::read_record(NodeId v) {
  return reader_.read(layout_.offset(v), layout_.stride());
}

// Searcher::expand with the neighbour list taken from the record just read.
// The record holds the ids before the in-RAM row's first -1, in row order, so
// the same neighbours are scored in the same order.
void SsdSearcher::expand(NodeId u) {
  ++stats_.work.nexp;
  const void* record = read_record(u);
  const uint32_t count = layout_.count(record);
  if (count > layout_.degree) {
    throw std::runtime_error("node " + std::to_string(u) + "'s record holds " +
                             std::to_string(count) + " neighbours, more than the degree");
  }
  const uint32_t* nb = layout_.ids(record);
  auto& mark = scratch_.mark;
  NodeId* fresh = scratch_.fresh.data();
  size_t m = 0;
  for (size_t j = 0; j < count; ++j) {
    const NodeId v = nb[j];
    if (mark[v] >= scored_) continue;
    mark[v] = scored_;
    fresh[m++] = v;
  }
  for (size_t i = 0; i < std::min(m, kPrefetchAhead); ++i) prefetch_vec(fresh[i]);
  for (size_t i = 0; i < m; ++i) {
    if (i + kPrefetchAhead < m) prefetch_vec(fresh[i + kPrefetchAhead]);
    offer(score(fresh[i]), fresh[i]);
  }
}

// Searcher::run_stage without the in-RAM neighbour prefetch and the step log.
void SsdSearcher::run_stage(size_t list_size) {
  stats_.stage_topk_inserts = 0;
  widen(list_size);
  auto& candidates = scratch_.candidates;
  while (!candidates.empty()) {
    const Neighbor next = candidates.front();
    if (scratch_.results.size() >= capacity_ && closer(scratch_.results.front(), next)) break;
    pop_min(candidates);
    if (scratch_.mark[next.id()] == expanded_mark()) continue;
    scratch_.mark[next.id()] = expanded_mark();
    expand(next.id());
  }
}

void SsdSearcher::finish(size_t list_size) {
  keep_pile_ = false;
  run_stage(list_size);
}

}  // namespace bb
