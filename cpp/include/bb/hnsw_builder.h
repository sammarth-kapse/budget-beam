// Builds an HNSW graph with hnswlib and exports it as flat arrays, and keeps
// hnswlib's own search available as the reference fixed-ef baseline.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bb/common.h"

namespace bb {

struct ExportedGraph {
  size_t degree = 0;            // base-layer slots per node (2 * M)
  std::vector<int32_t> adj;     // (n, degree), padded with -1
  size_t up_m = 0;              // upper-layer slots per level (M)
  std::vector<int64_t> up_ptr;  // (n + 1)
  std::vector<int32_t> up_nb;
  NodeId entry = 0;
  int max_level = 0;
};

class HnswIndex {
 public:
  HnswIndex(size_t dim, size_t capacity, size_t m, size_t ef_construction,
            size_t seed);
  HnswIndex(size_t dim, const std::string& path);  // load a saved index
  ~HnswIndex();

  // Row i of `vectors` gets label i.
  void add(const float* vectors, size_t n, int threads);
  void save(const std::string& path) const;
  size_t size() const;

  ExportedGraph export_graph() const;

  // hnswlib's native search, timed per query (fastest of `reps`).
  void search(const float* queries, size_t n_queries, size_t k, size_t ef,
              int reps, int32_t* ids, float* dists, double* seconds);

  // The same search, untimed and on `threads` threads.
  void search_untimed(const float* queries, size_t n_queries, size_t k, size_t ef,
                      int threads, int32_t* ids, float* dists);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bb
