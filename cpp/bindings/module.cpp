// Python bindings for the search core. Arrays go in and out as NumPy arrays;
// heavy calls release the GIL.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <thread>

#include "bb/hnsw_builder.h"
#include "bb/runner.h"
#include "bb/server.h"

namespace py = pybind11;
using namespace bb;

void bind_vamana(py::module_& m);  // bindings/vamana.cpp
void bind_disk(py::module_& m);    // bindings/disk.cpp

namespace {

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
py::array_t<T> zeros(std::initializer_list<size_t> shape) {
  return py::array_t<T>(std::vector<py::ssize_t>(shape.begin(), shape.end()));
}

int default_threads(int threads) {
  return threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
}

// Keeps the NumPy buffers alive for as long as the C++ view is in use.
struct PyGraph {
  Graph g;
  Array<float> vectors;
  Array<int32_t> adj;
  Array<int64_t> up_ptr;
  Array<int32_t> up_nb;
};

std::shared_ptr<PyGraph> make_graph(Array<float> vectors, Array<int32_t> adj,
                                    Array<int64_t> up_ptr, Array<int32_t> up_nb,
                                    size_t up_m, uint32_t entry, int max_level) {
  if (vectors.ndim() != 2 || adj.ndim() != 2 || vectors.shape(0) != adj.shape(0)) {
    throw std::invalid_argument("vectors must be (n, dim) and adj (n, degree)");
  }
  auto pg = std::make_shared<PyGraph>();
  pg->vectors = vectors;
  pg->adj = adj;
  pg->up_ptr = up_ptr;
  pg->up_nb = up_nb;
  Graph& g = pg->g;
  g.n = vectors.shape(0);
  g.dim = vectors.shape(1);
  g.degree = adj.shape(1);
  g.vectors = pg->vectors.data();
  g.adj = pg->adj.data();
  g.up_ptr = pg->up_ptr.data();
  g.up_nb = pg->up_nb.data();
  g.up_m = up_m;
  g.entry = entry;
  g.max_level = max_level;
  return pg;
}

std::shared_ptr<Forest> make_forest(std::vector<int32_t> feature,
                                    std::vector<double> threshold,
                                    std::vector<int32_t> left,
                                    std::vector<int32_t> right,
                                    std::vector<double> value,
                                    std::vector<uint8_t> nan_left,
                                    std::vector<int32_t> roots, double base) {
  auto f = std::make_shared<Forest>();
  f->feature = std::move(feature);
  f->threshold = std::move(threshold);
  f->left = std::move(left);
  f->right = std::move(right);
  f->value = std::move(value);
  f->nan_left = std::move(nan_left);
  f->roots = std::move(roots);
  f->base = base;
  return f;
}

void check_queries(const PyGraph& pg, const Array<float>& q) {
  if (q.ndim() != 2 || static_cast<size_t>(q.shape(1)) != pg.g.dim) {
    throw std::invalid_argument("queries must be (n, dim) with the graph's dim");
  }
}

py::dict trace(const PyGraph& pg, Array<float> queries, std::vector<int> schedule,
               size_t k, int threads) {
  check_queries(pg, queries);
  const size_t n = queries.shape(0), S = schedule.size();
  auto feats = zeros<float>({n, S, size_t(kNumFeatures)});
  auto ids = zeros<int32_t>({n, S, k});
  auto dists = zeros<float>({n, S, k});
  auto work = zeros<uint32_t>({n, S, 2});
  auto secs = zeros<float>({n, S});
  {
    py::gil_scoped_release release;
    trace_batch(pg.g, queries.data(), n, schedule, k, default_threads(threads),
                feats.mutable_data(), ids.mutable_data(), dists.mutable_data(),
                work.mutable_data(), secs.mutable_data());
  }
  return py::dict(py::arg("feats") = feats, py::arg("ids") = ids,
                  py::arg("dists") = dists, py::arg("work") = work,
                  py::arg("secs") = secs);
}

py::dict search(const PyGraph& pg, Array<float> queries, std::vector<int> schedule,
                std::shared_ptr<Policy> policy, size_t k, int threads) {
  check_queries(pg, queries);
  const size_t n = queries.shape(0);
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  auto stop = zeros<int32_t>({n});
  auto work = zeros<uint32_t>({n, 2});
  {
    py::gil_scoped_release release;
    search_batch(pg.g, queries.data(), n, schedule, policy.get(), k,
                 default_threads(threads), ids.mutable_data(), dists.mutable_data(),
                 stop.mutable_data(), work.mutable_data());
  }
  return py::dict(py::arg("ids") = ids, py::arg("dists") = dists,
                  py::arg("stop_stage") = stop, py::arg("work") = work);
}

using RunSpec = std::pair<std::vector<int>, std::shared_ptr<Policy>>;

py::dict time_runs(const PyGraph& pg, Array<float> queries,
                   const std::vector<RunSpec>& specs, size_t k, int reps) {
  check_queries(pg, queries);
  const size_t n = queries.shape(0), P = specs.size();
  std::vector<TimedRun> runs;
  for (const auto& s : specs) runs.push_back({s.first, s.second.get()});
  auto seconds = zeros<double>({P, n});
  auto ids = zeros<int32_t>({P, n, k});
  auto dists = zeros<float>({P, n, k});
  auto stop = zeros<int32_t>({P, n});
  auto work = zeros<uint32_t>({P, n, 2});
  auto checks = zeros<int32_t>({P, n});
  {
    py::gil_scoped_release release;
    time_batch(pg.g, queries.data(), n, runs, k, reps, seconds.mutable_data(),
               ids.mutable_data(), dists.mutable_data(), stop.mutable_data(),
               work.mutable_data(), checks.mutable_data());
  }
  return py::dict(py::arg("seconds") = seconds, py::arg("ids") = ids,
                  py::arg("dists") = dists, py::arg("stop_stage") = stop,
                  py::arg("work") = work, py::arg("n_checks") = checks);
}

void check_trace(const Array<float>& feats, const Array<uint32_t>& work) {
  if (feats.ndim() != 3 || feats.shape(2) != kNumFeatures || work.ndim() != 3 ||
      work.shape(0) != feats.shape(0) || work.shape(1) != feats.shape(1)) {
    throw std::invalid_argument("feats must be (n, S, F) and work (n, S, 2)");
  }
}

py::array_t<int32_t> replay(const Policy& policy, Array<float> feats,
                            Array<uint32_t> work) {
  check_trace(feats, work);
  auto stop = zeros<int32_t>({size_t(feats.shape(0))});
  replay_batch(policy, feats.data(), work.data(), feats.shape(0),
               static_cast<int>(feats.shape(1)), stop.mutable_data());
  return stop;
}

py::array_t<float> scores(const Policy& policy, Array<float> feats,
                          Array<uint32_t> work) {
  check_trace(feats, work);
  auto out = zeros<float>({size_t(feats.shape(0)), size_t(feats.shape(1))});
  {
    py::gil_scoped_release release;
    score_batch(policy, feats.data(), work.data(), feats.shape(0),
                static_cast<int>(feats.shape(1)), out.mutable_data());
  }
  return out;
}

py::dict serve_requests(const PyGraph& pg, Array<float> queries,
                        Array<int32_t> query_index, Array<double> arrival,
                        std::vector<int> schedule, std::shared_ptr<Policy> policy,
                        size_t k, int workers, float load_gain) {
  check_queries(pg, queries);
  const size_t n = query_index.shape(0);
  auto latency = zeros<double>({n});
  auto service = zeros<double>({n});
  auto stop = zeros<int32_t>({n});
  auto ids = zeros<int32_t>({n, k});
  {
    py::gil_scoped_release release;
    serve(pg.g, queries.data(), query_index.data(), arrival.data(), n, schedule,
          policy.get(), k, ServeConfig{workers, load_gain}, latency.mutable_data(),
          service.mutable_data(), stop.mutable_data(), ids.mutable_data());
  }
  return py::dict(py::arg("latency") = latency, py::arg("service") = service,
                  py::arg("stop_stage") = stop, py::arg("ids") = ids);
}

// Node ids in the order a single-stage search at `list_size` expands them.
std::vector<NodeId> expansion_order(const PyGraph& pg, Array<float> query,
                                    size_t list_size, size_t k) {
  Scratch scratch(pg.g.n, list_size);
  Searcher searcher(pg.g, scratch, k);
  std::vector<NodeId> order;
  searcher.record_expansions(&order);
  searcher.begin(query.data(), false);
  searcher.run_stage(list_size);
  return order;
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

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Budget Beam search core";
  m.attr("NUM_FEATURES") = static_cast<int>(kNumFeatures);
  m.def("feature_names", [] {
    std::vector<std::string> names;
    for (int i = 0; i < kNumFeatures; ++i) names.emplace_back(feature_name(i));
    return names;
  });

  py::class_<PyGraph, std::shared_ptr<PyGraph>>(m, "Graph")
      .def(py::init(&make_graph), py::arg("vectors"), py::arg("adj"),
           py::arg("up_ptr"), py::arg("up_nb"), py::arg("up_m"), py::arg("entry"),
           py::arg("max_level"))
      .def_property_readonly("n", [](const PyGraph& p) { return p.g.n; })
      .def_property_readonly("dim", [](const PyGraph& p) { return p.g.dim; });

  py::class_<Forest, std::shared_ptr<Forest>>(m, "Forest")
      .def(py::init(&make_forest))
      .def("predict", [](const Forest& f, Array<float> x) {
        auto out = zeros<double>({size_t(x.shape(0))});
        for (py::ssize_t i = 0; i < x.shape(0); ++i) {
          out.mutable_data()[i] = f.predict(x.data(i, 0));
        }
        return out;
      });

  py::class_<Policy, std::shared_ptr<Policy>>(m, "Policy");
  py::class_<BudgetBeamPolicy, Policy, std::shared_ptr<BudgetBeamPolicy>>(
      m, "BudgetBeamPolicy")
      .def(py::init([](std::shared_ptr<Forest> model, std::vector<int> horizons,
                       Array<float> work_mult, float lam, bool jump,
                       float price_growth, int max_stage) {
             std::vector<float> mult(work_mult.data(),
                                     work_mult.data() + work_mult.size());
             return std::make_shared<BudgetBeamPolicy>(model, horizons, mult, lam, jump,
                                                       price_growth, max_stage);
           }),
           py::arg("gain_model"), py::arg("horizons"), py::arg("work_mult"),
           py::arg("lam"), py::arg("jump") = false, py::arg("price_growth") = 1.f,
           py::arg("max_stage") = -1);
  py::class_<RecallTargetPolicy, Policy, std::shared_ptr<RecallTargetPolicy>>(
      m, "RecallTargetPolicy")
      .def(py::init<std::shared_ptr<Forest>, float>());
  py::class_<OneShotPolicy, Policy, std::shared_ptr<OneShotPolicy>>(m, "OneShotPolicy")
      .def(py::init<std::shared_ptr<Forest>, std::vector<float>, float>());
  py::class_<PatiencePolicy, Policy, std::shared_ptr<PatiencePolicy>>(
      m, "PatiencePolicy")
      .def(py::init<int>());

  m.def("trace", &trace, py::arg("graph"), py::arg("queries"), py::arg("schedule"),
        py::arg("k"), py::arg("threads") = 0);
  m.def("search", &search, py::arg("graph"), py::arg("queries"), py::arg("schedule"),
        py::arg("policy"), py::arg("k"), py::arg("threads") = 0);
  m.def("time_runs", &time_runs, py::arg("graph"), py::arg("queries"),
        py::arg("runs"), py::arg("k"), py::arg("reps") = 3);
  m.def("replay", &replay);
  m.def("scores", &scores);
  m.def("serve", &serve_requests, py::arg("graph"), py::arg("queries"),
        py::arg("query_index"), py::arg("arrival"), py::arg("schedule"),
        py::arg("policy"), py::arg("k"), py::arg("workers"),
        py::arg("load_gain") = 0.f);
  m.def("expansion_order", &expansion_order);

  bind_vamana(m);
  bind_disk(m);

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
           py::arg("reps") = 3);
}
