// What the driver writes: per-query ids and distance counts (.ivecs) and one
// summary.json with every run's pass times and checks.
#ifndef BB_BASELINES_SUMMARY_H_
#define BB_BASELINES_SUMMARY_H_

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace bb_baselines {

struct RunSummary {
  std::string name, mode;
  int ef = 0;
  size_t layer0_ndist = 0;      // the Faiss fork's own counter, whole counting pass
  bool ids_match = true;        // every timed pass returned the counting pass's ids
  double features_seconds = 0;  // darth_plus: query-vector features, all queries
  std::vector<double> pass_seconds;
};

inline void write_ivecs(const std::string& path, const int32_t* rows, size_t n, int dim) {
  std::ofstream out(path, std::ios::binary);
  for (size_t i = 0; i < n; ++i) {
    out.write(reinterpret_cast<const char*>(&dim), 4);
    out.write(reinterpret_cast<const char*>(rows + i * dim), 4 * dim);
  }
  if (!out) throw std::runtime_error("cannot write " + path);
}

inline void write_summary(const std::string& path, size_t n, long k, int reps, size_t warmup,
                          int threads, const std::vector<RunSummary>& runs,
                          const std::vector<std::vector<size_t>>& orders) {
  std::ofstream js(path);
  js.precision(17);
  js << "{\"n_queries\": " << n << ", \"k\": " << k << ", \"reps\": " << reps
     << ", \"warmup\": " << warmup << ", \"threads\": " << threads << ", \"runs\": [";
  for (size_t r = 0; r < runs.size(); ++r) {
    const RunSummary& s = runs[r];
    js << (r ? ", " : "") << "{\"name\": \"" << s.name << "\", \"mode\": \"" << s.mode
       << "\", \"ef\": " << s.ef << ", \"layer0_ndist\": " << s.layer0_ndist
       << ", \"ids_match_counting_pass\": " << (s.ids_match ? "true" : "false")
       << ", \"query_features_seconds\": " << s.features_seconds << ", \"pass_seconds\": [";
    for (size_t p = 0; p < s.pass_seconds.size(); ++p)
      js << (p ? ", " : "") << s.pass_seconds[p];
    js << "]}";
  }
  js << "], \"pass_orders\": [";
  for (size_t p = 0; p < orders.size(); ++p) {
    js << (p ? ", " : "") << "[";
    for (size_t i = 0; i < orders[p].size(); ++i) js << (i ? ", " : "") << orders[p][i];
    js << "]";
  }
  js << "]}\n";
  if (!js) throw std::runtime_error("cannot write " + path);
}

}  // namespace bb_baselines

#endif  // BB_BASELINES_SUMMARY_H_
