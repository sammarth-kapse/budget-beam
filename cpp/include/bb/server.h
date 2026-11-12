// An open-loop query server: requests arrive on a fixed timetable whether or
// not earlier ones have finished, as they would from many independent clients.
#pragma once

#include <vector>

#include "bb/graph.h"
#include "bb/policy.h"

namespace bb {

struct ServeConfig {
  int workers = 1;
  // Load control: each query's price is scaled by
  // 1 + load_gain * (queue length at dequeue / workers). 0 turns it off.
  float load_gain = 0.f;
};

// Serves n_requests queries; request i runs queries[query_index[i]] and is
// released at arrival[i] seconds after the start. All outputs have n_requests
// entries. latency = completion - scheduled arrival, so time spent waiting in
// the queue counts even when the server falls behind.
void serve(const Graph& graph, const float* queries, const int32_t* query_index,
           const double* arrival, size_t n_requests,
           const std::vector<int>& schedule, const Policy* policy, size_t k,
           const ServeConfig& config, double* latency, double* service,
           int32_t* stop_stage, int32_t* ids);

}  // namespace bb
