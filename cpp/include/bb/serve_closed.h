// A closed-loop query server: a fixed number of users, each sending its next
// request the moment its previous answer returns (no pause). Unlike the open
// loop (bb/server.h) the users slow down when the server does, so queueing is
// bounded by the number of users. Used only by the app's load test (task B1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bb/graph.h"
#include "bb/policy.h"

namespace bb {

struct ClosedConfig {
  int workers = 1;
  int clients = 1;
  // Load control, as ServeConfig: price scaled by 1 + load_gain * backlog / workers.
  float load_gain = 0.f;
  // Users stop sending new requests this many seconds after the start (requests
  // already sent are still answered); 0 sends every request of the plan.
  double seconds = 0.0;
};

// Where each request's outcome goes; every array has n_requests entries (ids
// and dists n_requests * k). Requests are sent in index order: request r runs
// queries[query_index[r]]. Requests never sent keep send = -1 and client = -1.
struct ClosedOutput {
  double* send = nullptr;    // seconds since the start the user sent it
  double* start = nullptr;   // a worker took it from the queue
  double* finish = nullptr;  // its answer was ready
  int32_t* client = nullptr;
  int32_t* stop_stage = nullptr;
  int32_t* final_list = nullptr;
  uint32_t* work = nullptr;  // (n, 2): ndist, nexp
  int32_t* ids = nullptr;
  float* dists = nullptr;
};

// Serves at most n_requests requests from `clients` users on `workers` polling
// threads (steady clock, as serve()). Returns how many requests were sent.
size_t serve_closed(const Graph& graph, const float* queries, const int32_t* query_index,
                    size_t n_requests, const std::vector<int>& schedule,
                    const Policy* policy, size_t k, const ClosedConfig& config,
                    const ClosedOutput& out);

}  // namespace bb
