#include "bb/server.h"

#include <algorithm>
#include <chrono>
#include <atomic>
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

// FIFO of request indices shared by the dispatcher and the workers.
// Workers poll instead of sleeping: waking a sleeping thread takes tens of
// microseconds, which is as long as a whole query.
class RequestQueue {
 public:
  void push(size_t request) {
    std::lock_guard<std::mutex> lock(mutex_);
    items_.push_back(request);
  }

  void close() { closed_.store(true); }

  // Spins until a request is available. Returns false once closed and drained.
  bool pop(size_t* request, size_t* backlog) {
    for (size_t spins = 0;; ++spins) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!items_.empty()) {
          *request = items_.front();
          items_.pop_front();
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
  std::atomic<bool> closed_{false};
};

// Sleeps for most of the wait, then spins, to hit the arrival time closely.
void wait_until(Clock::time_point start, double at_seconds) {
  const auto target = start + std::chrono::duration_cast<Clock::duration>(
                                  std::chrono::duration<double>(at_seconds));
  const auto slack = std::chrono::microseconds(200);
  if (target - Clock::now() > slack) std::this_thread::sleep_until(target - slack);
  while (Clock::now() < target) {
  }
}

}  // namespace

void serve(const Graph& graph, const float* queries, const int32_t* query_index,
           const double* arrival, size_t n_requests,
           const std::vector<int>& schedule, const Policy* policy, size_t k,
           const ServeConfig& config, double* latency, double* service,
           int32_t* stop_stage, int32_t* ids) {
  const int widest = *std::max_element(schedule.begin(), schedule.end());
  RequestQueue queue;
  const auto start = Clock::now();

  auto worker = [&] {
    Scratch scratch(graph.n, widest);
    Searcher searcher(graph, scratch, k);
    FeatureExtractor fx;
    std::vector<int32_t> local_ids(k);
    size_t r, backlog;
    while (queue.pop(&r, &backlog)) {
      const float scale =
          1.f + config.load_gain * static_cast<float>(backlog) / config.workers;
      const double began = seconds_since(start);
      const QueryResult res =
          run_query(searcher, fx, schedule, policy,
                    queries + size_t(query_index[r]) * graph.dim,
                    ids ? ids + r * k : local_ids.data(), nullptr, nullptr, scale);
      const double done = seconds_since(start);
      service[r] = done - began;
      latency[r] = done - arrival[r];
      stop_stage[r] = res.stop_stage;
    }
  };

  std::vector<std::thread> pool;
  for (int w = 0; w < config.workers; ++w) pool.emplace_back(worker);
  for (size_t r = 0; r < n_requests; ++r) {
    wait_until(start, arrival[r]);
    queue.push(r);
  }
  queue.close();
  for (auto& t : pool) t.join();
}

}  // namespace bb
