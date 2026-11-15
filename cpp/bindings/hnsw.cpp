// Python bindings for the hnswlib builder and its reference search.
#include <pybind11/stl.h>

#include <algorithm>
#include <thread>

#include "bb/hnsw_builder.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

namespace {

int default_threads(int threads) {
  return threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
}

py::dict export_hnsw(const HnswIndex& index) {
  ExportedGraph g = index.export_graph();
  const size_t n = index.size();
  auto adj = zeros<int32_t>({n, g.degree});
  std::copy(g.adj.begin(), g.adj.end(), adj.mutable_data());
  return py::dict(py::arg("adj") = adj,
                  py::arg("up_ptr") = py::array_t<int64_t>(g.up_ptr.size(), g.up_ptr.data()),
                  py::arg("up_nb") = py::array_t<int32_t>(g.up_nb.size(), g.up_nb.data()),
                  py::arg("up_m") = g.up_m, py::arg("entry") = g.entry,
                  py::arg("max_level") = g.max_level);
}

py::tuple hnsw_search(HnswIndex& index, Array<float> queries, size_t k, size_t ef,
                      int reps) {
  const size_t n = queries.shape(0);
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  auto seconds = zeros<double>({n});
  {
    py::gil_scoped_release release;
    index.search(queries.data(), n, k, ef, reps, ids.mutable_data(),
                 dists.mutable_data(), seconds.mutable_data());
  }
  return py::make_tuple(ids, dists, seconds);
}

py::tuple hnsw_search_untimed(HnswIndex& index, Array<float> queries, size_t k, size_t ef,
                              int threads) {
  const size_t n = queries.shape(0);
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  {
    py::gil_scoped_release release;
    index.search_untimed(queries.data(), n, k, ef, default_threads(threads),
                         ids.mutable_data(), dists.mutable_data());
  }
  return py::make_tuple(ids, dists);
}

}  // namespace

void bind_hnsw(py::module_& m) {
  py::class_<HnswIndex>(m, "HnswIndex")
      .def(py::init<size_t, size_t, size_t, size_t, size_t>(), py::arg("dim"),
           py::arg("capacity"), py::arg("m") = 16, py::arg("ef_construction") = 200,
           py::arg("seed") = 100)
      .def_static("load", [](size_t dim, const std::string& path) {
        return std::make_unique<HnswIndex>(dim, path);
      })
      .def("add", [](HnswIndex& index, Array<float> x, int threads) {
        py::gil_scoped_release release;
        index.add(x.data(), x.shape(0), default_threads(threads));
      }, py::arg("vectors"), py::arg("threads") = 0)
      .def("save", &HnswIndex::save)
      .def("export_graph", &export_hnsw)
      .def("search", &hnsw_search, py::arg("queries"), py::arg("k"), py::arg("ef"),
           py::arg("reps") = 3)
      .def("search_untimed", &hnsw_search_untimed, py::arg("queries"), py::arg("k"),
           py::arg("ef"), py::arg("threads") = 0);
}
