#include "bb/hnsw_builder.h"

#include <chrono>
#include <limits>
#include <queue>
#include <utility>

#include "bb/runner.h"
#include "hnswlib/hnswlib.h"

namespace bb {

struct HnswIndex::Impl {
  explicit Impl(size_t dim) : space(dim) {}
  hnswlib::L2Space space;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
  size_t dim = 0;
};

HnswIndex::HnswIndex(size_t dim, size_t capacity, size_t m, size_t ef_construction,
                     size_t seed)
    : impl_(new Impl(dim)) {
  impl_->dim = dim;
  impl_->index.reset(new hnswlib::HierarchicalNSW<float>(
      &impl_->space, capacity, m, ef_construction, seed));
}

HnswIndex::HnswIndex(size_t dim, const std::string& path) : impl_(new Impl(dim)) {
  impl_->dim = dim;
  impl_->index.reset(new hnswlib::HierarchicalNSW<float>(&impl_->space, path));
}

HnswIndex::~HnswIndex() = default;

void HnswIndex::add(const float* vectors, size_t n, int threads) {
  auto& index = *impl_->index;
  const size_t dim = impl_->dim;
  if (n == 0) return;
  index.addPoint(vectors, 0);  // first point alone: it becomes the entry node
  parallel_for(n - 1, threads, [&](size_t i, int) {
    index.addPoint(vectors + (i + 1) * dim, i + 1);
  });
}

void HnswIndex::save(const std::string& path) const { impl_->index->saveIndex(path); }

size_t HnswIndex::size() const { return impl_->index->cur_element_count; }

ExportedGraph HnswIndex::export_graph() const {
  const auto& index = *impl_->index;
  const size_t n = index.cur_element_count;
  ExportedGraph g;
  g.degree = index.maxM0_;
  g.up_m = index.maxM_;
  g.adj.assign(n * g.degree, -1);
  g.up_ptr.assign(n + 1, 0);

  // Internal ids follow insertion order, which differs from labels when the
  // build is parallel. Everything exported is keyed by label (= row index).
  std::vector<int> level_of(n);
  for (size_t i = 0; i < n; ++i) {
    level_of[index.getExternalLabel(i)] = index.element_levels_[i];
  }
  for (size_t v = 0; v < n; ++v) {
    g.up_ptr[v + 1] = g.up_ptr[v] + int64_t(level_of[v]) * int64_t(g.up_m);
  }
  g.up_nb.assign(g.up_ptr[n], -1);

  for (size_t i = 0; i < n; ++i) {
    const size_t v = index.getExternalLabel(i);
    for (int level = 0; level <= index.element_levels_[i]; ++level) {
      auto* list = index.get_linklist_at_level(i, level);
      const size_t count = index.getListCount(list);
      const auto* nb = reinterpret_cast<const hnswlib::tableint*>(list + 1);
      int32_t* out = level == 0 ? &g.adj[v * g.degree]
                                : &g.up_nb[g.up_ptr[v] + size_t(level - 1) * g.up_m];
      for (size_t j = 0; j < count; ++j) {
        out[j] = static_cast<int32_t>(index.getExternalLabel(nb[j]));
      }
    }
  }
  g.entry = static_cast<NodeId>(index.getExternalLabel(index.enterpoint_node_));
  g.max_level = index.maxlevel_;
  return g;
}

namespace {

using Found = std::priority_queue<std::pair<float, hnswlib::labeltype>>;

void copy_found(Found found, size_t k, int32_t* ids, float* dists) {
  for (size_t j = 0; j < k; ++j) {
    ids[j] = -1;
    dists[j] = std::numeric_limits<float>::infinity();
  }
  for (size_t j = found.size(); j-- > 0;) {  // results pop farthest-first
    ids[j] = static_cast<int32_t>(found.top().second);
    dists[j] = found.top().first;
    found.pop();
  }
}

}  // namespace

void HnswIndex::search(const float* queries, size_t n_queries, size_t k, size_t ef,
                       int reps, int32_t* ids, float* dists, double* seconds) {
  using Clock = std::chrono::steady_clock;
  auto& index = *impl_->index;
  index.setEf(ef);
  if (seconds) {
    std::fill(seconds, seconds + n_queries, std::numeric_limits<double>::infinity());
  }
  // Whole passes over the queries, so every search starts with a cold cache.
  for (int rep = 0; rep < reps; ++rep) {
    for (size_t i = 0; i < n_queries; ++i) {
      const auto t0 = Clock::now();
      auto found = index.searchKnn(queries + i * impl_->dim, k);
      const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
      if (seconds) seconds[i] = std::min(seconds[i], dt);
      copy_found(std::move(found), k, ids + i * k, dists + i * k);
    }
  }
}

void HnswIndex::search_untimed(const float* queries, size_t n_queries, size_t k,
                               size_t ef, int threads, int32_t* ids, float* dists) {
  auto& index = *impl_->index;
  index.setEf(ef);
  parallel_for(n_queries, threads, [&](size_t i, int) {
    copy_found(index.searchKnn(queries + i * impl_->dim, k), k, ids + i * k, dists + i * k);
  });
}

}  // namespace bb
