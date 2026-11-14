#include "bb/vamana_builder.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>

#include "bb/distance.h"
#include "bb/parallel.inl"

namespace bb {

namespace {
bool closer(const Neighbor& a, const Neighbor& b) {
  return a.dist < b.dist || (a.dist == b.dist && a.node < b.node);
}

// One entry of the build-time search list.
struct Candidate {
  float dist;
  NodeId node;
  bool expanded;
};
}  // namespace

std::vector<NodeId> robust_prune(const float* vectors, size_t dim, NodeId node,
                                 std::vector<Neighbor> pool, float alpha, size_t r,
                                 size_t max_candidates) {
  std::sort(pool.begin(), pool.end(), closer);
  if (pool.size() > max_candidates) pool.resize(max_candidates);
  // occlusion[j]: largest d(node, j) / d(chosen, j) over the chosen neighbours;
  // j stays eligible in a round while it is at most that round's alpha.
  std::vector<float> occlusion(pool.size(), 0.f);
  constexpr float kTaken = std::numeric_limits<float>::max();
  std::vector<NodeId> out;
  out.reserve(r);
  for (float cur = 1.f; cur <= alpha && out.size() < r; cur *= 1.2f) {
    for (size_t i = 0; i < pool.size() && out.size() < r; ++i) {
      if (occlusion[i] > cur) continue;
      occlusion[i] = kTaken;
      if (pool[i].node != node) out.push_back(pool[i].node);
      const float* chosen = vectors + size_t(pool[i].node) * dim;
      for (size_t j = i + 1; j < pool.size(); ++j) {
        if (occlusion[j] > alpha) continue;
        const float djk = l2sq(vectors + size_t(pool[j].node) * dim, chosen, dim);
        occlusion[j] = djk == 0 ? kTaken : std::max(occlusion[j], pool[j].dist / djk);
      }
    }
  }
  return out;
}

// Per-thread scratch: visited stamps, the search list, the expanded set V.
struct VamanaBuilder::Worker {
  explicit Worker(size_t n) : visited(n, 0) {}
  std::vector<uint32_t> visited;
  uint32_t epoch = 0;
  std::vector<Candidate> list;      // sorted by distance, at most build_l entries
  std::vector<Neighbor> expanded;   // every node expanded, with its distance
  std::vector<NodeId> nbr_copy;
};

VamanaBuilder::VamanaBuilder(const float* vectors, size_t n, size_t dim,
                             const VamanaParams& params)
    : vectors_(vectors), n_(n), dim_(dim), params_(params), nbrs_(n),
      locks_(new std::mutex[n]) {}

VamanaBuilder::~VamanaBuilder() = default;

// The point closest to the centroid (library: calculate_medoid).
NodeId VamanaBuilder::medoid() const {
  std::vector<double> sum(dim_, 0.0);
  for (size_t i = 0; i < n_; ++i) {
    for (size_t j = 0; j < dim_; ++j) sum[j] += vec(NodeId(i))[j];
  }
  std::vector<float> centre(dim_);
  for (size_t j = 0; j < dim_; ++j) centre[j] = static_cast<float>(sum[j] / double(n_));
  NodeId best = 0;
  float best_d = std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n_; ++i) {
    const float d = l2sq(centre.data(), vec(NodeId(i)), dim_);
    if (d < best_d) best_d = d, best = NodeId(i);
  }
  return best;
}

// Best-first search from the medoid with list size build_l; fills w.expanded
// with every node it expands (the paper's visited set V).
void VamanaBuilder::greedy_search(Worker& w, const float* query) const {
  if (++w.epoch == 0) {
    std::fill(w.visited.begin(), w.visited.end(), 0);
    w.epoch = 1;
  }
  const size_t cap = params_.build_l;
  w.list.clear();
  w.expanded.clear();
  w.visited[entry_] = w.epoch;
  w.list.push_back({l2sq(query, vec(entry_), dim_), entry_, false});
  for (size_t cur = 0; cur < w.list.size();) {
    const Candidate c = w.list[cur];
    w.list[cur].expanded = true;
    w.expanded.push_back({c.dist, c.node});
    {
      std::lock_guard<std::mutex> guard(locks_[c.node]);
      w.nbr_copy = nbrs_[c.node];
    }
    for (NodeId v : w.nbr_copy) {
      if (w.visited[v] == w.epoch) continue;
      w.visited[v] = w.epoch;
      const float d = l2sq(query, vec(v), dim_);
      if (w.list.size() == cap && d >= w.list.back().dist) continue;
      auto at = std::upper_bound(w.list.begin(), w.list.end(), d,
                                 [](float x, const Candidate& y) { return x < y.dist; });
      w.list.insert(at, {d, v, false});
      if (w.list.size() > cap) w.list.pop_back();
    }
    cur = 0;
    while (cur < w.list.size() && w.list[cur].expanded) ++cur;
  }
}

std::vector<NodeId> VamanaBuilder::prune(NodeId node, std::vector<Neighbor> pool) const {
  return robust_prune(vectors_, dim_, node, std::move(pool), params_.alpha, params_.r,
                      params_.build_c);
}

// Distinct ids other than `node`, scored against `node`.
std::vector<Neighbor> VamanaBuilder::scored(NodeId node, const std::vector<NodeId>& ids) const {
  std::vector<NodeId> unique(ids);
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  std::vector<Neighbor> pool;
  pool.reserve(unique.size());
  for (NodeId v : unique) {
    if (v != node) pool.push_back({l2sq(vec(node), vec(v), dim_), v});
  }
  return pool;
}

// Adds node to each new neighbour's list; a full list is pruned with the
// new edge included (library: inter_insert).
void VamanaBuilder::add_back_edges(NodeId node, const std::vector<NodeId>& out, Worker& w) {
  const size_t full = static_cast<size_t>(params_.slack * float(params_.r));
  for (NodeId dest : out) {
    bool prune_needed = false;
    {
      std::lock_guard<std::mutex> guard(locks_[dest]);
      auto& list = nbrs_[dest];
      if (std::find(list.begin(), list.end(), node) != list.end()) continue;
      if (list.size() < full) {
        list.push_back(node);
      } else {
        w.nbr_copy = list;
        w.nbr_copy.push_back(node);
        prune_needed = true;
      }
    }
    if (!prune_needed) continue;
    std::vector<NodeId> pruned = prune(dest, scored(dest, w.nbr_copy));
    std::lock_guard<std::mutex> guard(locks_[dest]);
    nbrs_[dest] = std::move(pruned);
  }
}

VamanaGraph VamanaBuilder::build(int threads) {
  threads = std::max(1, threads);
  entry_ = medoid();
  std::vector<NodeId> order(n_);
  std::iota(order.begin(), order.end(), NodeId(0));
  std::shuffle(order.begin(), order.end(), std::mt19937_64(params_.seed));

  std::vector<Worker> workers;
  workers.reserve(threads);
  for (int t = 0; t < threads; ++t) workers.emplace_back(n_);

  parallel_for(n_, threads, [&](size_t i, int t) {
    Worker& w = workers[t];
    const NodeId p = order[i];
    greedy_search(w, vec(p));
    std::vector<Neighbor> pool;
    pool.reserve(w.expanded.size());
    for (const Neighbor& x : w.expanded) {
      if (x.node != p) pool.push_back(x);
    }
    std::vector<NodeId> out = prune(p, std::move(pool));
    {
      std::lock_guard<std::mutex> guard(locks_[p]);
      nbrs_[p] = out;
    }
    add_back_edges(p, out, w);
  });

  // Final cleanup: back-edges may leave up to slack * r; bring every node to r.
  parallel_for(n_, threads, [&](size_t i, int) {
    if (nbrs_[i].size() > params_.r) {
      nbrs_[i] = prune(NodeId(i), scored(NodeId(i), nbrs_[i]));
    }
  });

  VamanaGraph g;
  g.degree = params_.r;
  g.entry = entry_;
  g.adj.assign(n_ * g.degree, -1);
  for (size_t i = 0; i < n_; ++i) {
    std::copy(nbrs_[i].begin(), nbrs_[i].end(), g.adj.begin() + i * g.degree);
  }
  return g;
}

}  // namespace bb
