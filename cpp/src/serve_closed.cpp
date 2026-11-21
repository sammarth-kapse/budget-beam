#include "bb/serve_closed.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <thread>

#include "bb/runner.h"

namespace bb {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// FIFO of request indices, polled as in server.cpp (waking a sleeping thread
// takes about as long as a whole query), except that an idle worker reads an
// atomic count and takes the lock only when a request is waiting. Here a worker
// pushes the next request itself, and idle workers taking the lock in a tight
// loop held that push back by about 0.2 ms (2 workers, 1 user).
class PollQueue {
 public:
  void push(size_t request) {
    std::lock_guard<std::mutex> lock(mutex_);
    items_.push_back(request);
    size_.fetch_add(1, std::memory_order_release);
  }

  void close() { closed_.store(true); }

  bool pop(size_t* request, size_t* backlog) {
    for (size_t spins = 0;; ++spins) {
      if (size_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!items_.empty()) {
          *request = items_.front();
          items_.pop_front();
          size_.fetch_sub(1, std::memory_order_relaxed);
          *backlog = items_.size();
          return true;
        }
      }
      if (closed_.load()) return false;
      if (spins % 4096 == 4095) std::this_thread::yield();
    }
  }

 private:
  std::mutex mutex_;
  std::deque<size_t> items_;
  std::atomic<size_t> size_{0};
  std::atomic<bool> closed_{false};
};

}  // namespace

size_t serve_closed(const Graph& graph, const float* queries, const int32_t* query_index,
                    size_t n_requests, const std::vector<int>& schedule,
                    const Policy* policy, size_t k, const ClosedConfig& config,
                    const ClosedOutput& out) {
  std::fill(out.send, out.send + n_requests, -1.0);
  std::fill(out.client, out.client + n_requests, -1);
  const int widest = *std::max_element(schedule.begin(), schedule.end());
  PollQueue queue;
  std::atomic<size_t> next{0};
  std::atomic<int> active{config.clients};  // users with a request outstanding
  const auto start = Clock::now();

  // A user sends the next request of the plan, or stops (plan used up or time over).
  auto send = [&](int client) {
    if (config.seconds > 0 && seconds_since(start) >= config.seconds) return false;
    const size_t r = next.fetch_add(1);
    if (r >= n_requests) return false;
    out.client[r] = client;
    out.send[r] = seconds_since(start);
    queue.push(r);
    return true;
  };
  auto send_or_stop = [&](int client) {
    if (!send(client) && active.fetch_sub(1) == 1) queue.close();
  };

  auto worker = [&] {
    Scratch scratch(graph.n, widest);
    Searcher searcher(graph, scratch, k);
    FeatureExtractor fx;
    size_t r, backlog;
    while (queue.pop(&r, &backlog)) {
      const float scale =
          1.f + config.load_gain * static_cast<float>(backlog) / config.workers;
      const double began = seconds_since(start);
      const QueryResult res =
          run_query(searcher, fx, schedule, policy,
                    queries + size_t(query_index[r]) * graph.dim, out.ids + r * k,
                    out.dists + r * k, nullptr, scale);
      const double done = seconds_since(start);
      out.start[r] = began;
      out.finish[r] = done;
      out.stop_stage[r] = res.stop_stage;
      out.final_list[r] = res.final_list;
      out.work[2 * r] = res.work.ndist;
      out.work[2 * r + 1] = res.work.nexp;
      send_or_stop(out.client[r]);  // the answer is back: this user sends again
    }
  };

  std::vector<std::thread> pool;
  for (int w = 0; w < config.workers; ++w) pool.emplace_back(worker);
  for (int c = 0; c < config.clients; ++c) send_or_stop(c);
  for (auto& t : pool) t.join();
  return std::min(next.load(), n_requests);
}

}  // namespace bb
