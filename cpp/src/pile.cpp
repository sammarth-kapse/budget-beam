#include "bb/pile.h"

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

size_t count_upto(const uint64_t* begin, const uint64_t* end, uint64_t last) {
  size_t count = 0;
  for (const uint64_t* p = begin; p != end; ++p) count += *p <= last;
  return count;
}
}  // namespace

void Pile::clear() {
  items_.clear();
  runs_.clear();
  open_ = 0;
  open_min_ = kNone;
}

size_t Pile::size() const {
  size_t n = items_.size() - open_;
  for (const Run& r : runs_) n += r.end - r.begin;
  return n;
}

void Pile::close_batch() {
  const size_t end = items_.size();
  if (end == open_) return;
  runs_.push_back({static_cast<uint32_t>(open_), static_cast<uint32_t>(end), open_min_,
                   false});
  open_ = end;
  open_min_ = kNone;
}

void Pile::take(size_t n, std::vector<Neighbor>& out) {
  out.clear();
  close_batch();
  if (n == 0 || runs_.empty()) return;
  // Merge the runs closest first: a small heap of run indices by their tops.
  const auto later = [this](uint32_t a, uint32_t b) { return runs_[b].top < runs_[a].top; };
  order_.clear();
  for (uint32_t r = 0; r < runs_.size(); ++r) order_.push_back(r);
  std::make_heap(order_.begin(), order_.end(), later);
  while (out.size() < n && !order_.empty()) {
    std::pop_heap(order_.begin(), order_.end(), later);
    const uint32_t r = order_.back();
    Run& run = runs_[r];
    uint64_t* const first = items_.data() + run.begin;
    if (!run.heap) {  // reached for the first time: its top becomes the root
      std::make_heap(first, items_.data() + run.end, Farther{});
      run.heap = true;
    }
    out.push_back(from_order_key(run.top));
    std::pop_heap(first, items_.data() + run.end, Farther{});
    --run.end;
    if (run.end > run.begin) {
      run.top = *first;
      std::push_heap(order_.begin(), order_.end(), later);
    } else {
      order_.pop_back();
    }
  }
  runs_.erase(std::remove_if(runs_.begin(), runs_.end(),
                             [](const Run& r) { return r.end == r.begin; }),
              runs_.end());
}

size_t Pile::count_within(float limit) const {
  const uint64_t last = last_key_within(limit);  // dist <= limit iff key <= last
  const uint64_t* const items = items_.data();
  size_t count = 0;
  if (open_min_ <= last) count += count_upto(items + open_, items + items_.size(), last);
  for (const Run& r : runs_) {
    if (r.top > last) continue;  // its closest entry is beyond the limit
    const uint64_t* heap = items + r.begin;
    if (!r.heap) {
      count += count_upto(heap, items + r.end, last);
      continue;
    }
    // In a heap no entry is closer than its parent, so a slot beyond the
    // limit ends the walk below it.
    const uint32_t size = r.end - r.begin;
    stack_.clear();
    stack_.push_back(0);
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
