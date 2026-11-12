// Minimal work-sharing loop: threads pull indices from a shared counter.
#pragma once

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace bb {

template <typename Fn>
void parallel_for(size_t n, int threads, Fn&& fn) {
  threads = std::max(1, std::min<int>(threads, static_cast<int>(std::max<size_t>(n, 1))));
  if (threads == 1) {
    for (size_t i = 0; i < n; ++i) fn(i, 0);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  pool.reserve(threads);
  for (int w = 0; w < threads; ++w) {
    pool.emplace_back([&, w] {
      for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i, w);
    });
  }
  for (auto& t : pool) t.join();
}

}  // namespace bb
