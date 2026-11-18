#include "bb/pile_eager.h"

#include <algorithm>
#include <functional>

namespace bb {

namespace {
// A std heap with this comparison keeps the closest entry on top.
using Farther = std::greater<uint64_t>;

// The largest order key whose distance is at most `limit` (limit >= 0).
uint64_t last_key_within(float limit) {
  return order_key(Neighbor{limit, ~NodeId{0}});
}
}  // namespace

void EagerPile::clear() {
  items_.clear();
  runs_.clear();
  open_ = 0;
}

size_t EagerPile::size() const {
  size_t n = items_.size() - open_;
  for (const Run& r : runs_) n += r.end - r.begin;
  return n;
}

void EagerPile::seal() {
  const size_t end = items_.size();
  if (end == open_) return;
  std::make_heap(items_.begin() + open_, items_.end(), Farther{});
  runs_.push_back({static_cast<uint32_t>(open_), static_cast<uint32_t>(end)});
  open_ = end;
}

void EagerPile::take(size_t n, std::vector<Neighbor>& out) {
  out.clear();
  seal();
  if (n == 0 || runs_.empty()) return;
  // Merge the runs closest first: a small heap of run indices by their tops.
  const auto top = [this](uint32_t r) { return items_[runs_[r].begin]; };
  const auto later = [&](uint32_t a, uint32_t b) { return top(b) < top(a); };
  order_.clear();
  for (uint32_t r = 0; r < runs_.size(); ++r) order_.push_back(r);
  std::make_heap(order_.begin(), order_.end(), later);
  while (out.size() < n && !order_.empty()) {
    std::pop_heap(order_.begin(), order_.end(), later);
    const uint32_t r = order_.back();
    Run& run = runs_[r];
    out.push_back(from_order_key(items_[run.begin]));
    std::pop_heap(items_.begin() + run.begin, items_.begin() + run.end, Farther{});
    --run.end;
    if (run.end > run.begin) {
      std::push_heap(order_.begin(), order_.end(), later);
    } else {
      order_.pop_back();
    }
  }
  runs_.erase(std::remove_if(runs_.begin(), runs_.end(),
                             [](const Run& r) { return r.end == r.begin; }),
              runs_.end());
}

size_t EagerPile::count_within(float limit) const {
  const uint64_t last = last_key_within(limit);  // dist <= limit iff key <= last
  size_t count = 0;
  for (size_t i = open_; i < items_.size(); ++i) count += items_[i] <= last;
  // In a run no entry is closer than its parent, so a slot beyond the limit
  // ends the walk below it.
  for (const Run& r : runs_) {
    const uint64_t* heap = items_.data() + r.begin;
    const uint32_t size = r.end - r.begin;
    stack_.clear();
    if (size > 0 && heap[0] <= last) stack_.push_back(0);
    while (!stack_.empty()) {
      const uint32_t i = stack_.back();
      stack_.pop_back();
      ++count;
      for (uint32_t c = 2 * i + 1; c <= 2 * i + 2 && c < size; ++c) {
        if (heap[c] <= last) stack_.push_back(c);
      }
    }
  }
  return count;
}

}  // namespace bb
