// Python bindings for the Vamana builder.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <stdexcept>
#include <thread>

#include "bb/distance.h"
#include "bb/vamana_builder.h"

namespace py = pybind11;
using namespace bb;

namespace {

using Vectors = py::array_t<float, py::array::c_style | py::array::forcecast>;

void check_vectors(const Vectors& x) {
  if (x.ndim() != 2 || x.shape(0) == 0) throw std::invalid_argument("vectors must be (n, dim)");
}

py::dict build_vamana(Vectors vectors, size_t r, size_t build_l, size_t build_c,
                      float alpha, uint64_t seed, int threads) {
  check_vectors(vectors);
  const size_t n = vectors.shape(0);
  VamanaParams params;
  params.r = r;
  params.build_l = build_l;
  params.build_c = build_c;
  params.alpha = alpha;
  params.seed = seed;
  if (threads <= 0) threads = static_cast<int>(std::thread::hardware_concurrency());
  VamanaGraph g;
  {
    py::gil_scoped_release release;
    g = VamanaBuilder(vectors.data(), n, vectors.shape(1), params).build(threads);
  }
  py::array_t<int32_t> adj({n, g.degree});
  std::copy(g.adj.begin(), g.adj.end(), adj.mutable_data());
  return py::dict(py::arg("adj") = adj, py::arg("entry") = g.entry);
}

// RobustPrune of `node` over `candidates`, for tests.
std::vector<NodeId> vamana_prune(Vectors vectors, NodeId node, std::vector<NodeId> candidates,
                                 float alpha, size_t r, size_t max_candidates) {
  check_vectors(vectors);
  const size_t dim = vectors.shape(1);
  const float* x = vectors.data();
  std::vector<Neighbor> pool;
  for (NodeId v : candidates) pool.push_back({l2sq(x + node * dim, x + v * dim, dim), v});
  return robust_prune(x, dim, node, std::move(pool), alpha, r, max_candidates);
}

}  // namespace

void bind_vamana(py::module_& m) {
  m.def("build_vamana", &build_vamana, py::arg("vectors"), py::arg("r") = 64,
        py::arg("build_l") = 100, py::arg("build_c") = 750, py::arg("alpha") = 1.2f,
        py::arg("seed") = 100, py::arg("threads") = 0);
  m.def("vamana_prune", &vamana_prune, py::arg("vectors"), py::arg("node"),
        py::arg("candidates"), py::arg("alpha"), py::arg("r"), py::arg("max_candidates"));
}
