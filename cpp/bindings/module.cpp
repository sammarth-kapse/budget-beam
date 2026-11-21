// Python bindings for the search core. Arrays go in and out as NumPy arrays;
// heavy calls release the GIL.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <thread>

#include "bb/frontier_ext.h"
#include "bb/runner.h"
#include "bb/server.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

void bind_vamana(py::module_& m);  // bindings/vamana.cpp
void bind_disk(py::module_& m);    // bindings/disk.cpp
void bind_timing(py::module_& m);  // bindings/timing.cpp
void bind_hnsw(py::module_& m);    // bindings/hnsw.cpp
void bind_kernel(py::module_& m);  // bindings/kernel.cpp
void bind_walk(py::module_& m);    // bindings/walk.cpp
void bind_serve_closed(py::module_& m);  // bindings/serve_closed.cpp

namespace {

int default_threads(int threads) {
  return threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
}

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
                                    std::vector<int32_t> roots, double base,
                                    int32_t map_input, std::vector<int32_t> map_start,
                                    std::vector<double> map_x, std::vector<double> map_y) {
  if (map_input >= 0 && (map_start.size() < 2 || map_x.size() != map_y.size() ||
                         map_start.back() != static_cast<int32_t>(map_x.size()))) {
    throw std::invalid_argument("map_start must hold n_maps + 1 offsets into map_x / map_y");
  }
  auto f = std::make_shared<Forest>();
  f->feature = std::move(feature);
  f->threshold = std::move(threshold);
  f->left = std::move(left);
  f->right = std::move(right);
  f->value = std::move(value);
  f->nan_left = std::move(nan_left);
  f->roots = std::move(roots);
  f->base = base;
  f->map_input = map_input;
  f->map_start = std::move(map_start);
  f->map_x = std::move(map_x);
  f->map_y = std::move(map_y);
  return f;
}

// ext = true: the separate trace_batch_ext (bb/frontier_ext.h), which also
// returns the seven frontier values and no seconds; otherwise trace_batch.
py::dict trace(const PyGraph& pg, Array<float> queries, std::vector<int> schedule,
               size_t k, int threads, bool ext) {
  check_queries(pg, queries);
  check_schedule(schedule, k);
  const size_t n = queries.shape(0), S = schedule.size();
  auto feats = zeros<float>({n, S, size_t(kNumFeatures)});
  auto ids = zeros<int32_t>({n, S, k});
  auto dists = zeros<float>({n, S, k});
  auto work = zeros<uint32_t>({n, S, 2});
  if (ext) {
    auto values = zeros<float>({n, S, size_t(kNumExt)});
    {
      py::gil_scoped_release release;
      trace_batch_ext(pg.g, queries.data(), n, schedule, k, default_threads(threads),
                      feats.mutable_data(), ids.mutable_data(), dists.mutable_data(),
                      work.mutable_data(), values.mutable_data());
    }
    return py::dict(py::arg("feats") = feats, py::arg("ids") = ids,
                    py::arg("dists") = dists, py::arg("work") = work,
                    py::arg("ext") = values);
  }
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

// One price multiplier per query, or null (1 for every query).
const float* per_query(const std::optional<Array<float>>& price_scale, size_t n) {
  if (!price_scale) return nullptr;
  if (price_scale->ndim() != 1 || static_cast<size_t>(price_scale->shape(0)) != n) {
    throw std::invalid_argument("price_scale must hold one value per query");
  }
  return price_scale->data();
}

py::dict search(const PyGraph& pg, Array<float> queries, std::vector<int> schedule,
                std::shared_ptr<Policy> policy, size_t k, int threads,
                std::optional<Array<float>> price_scale) {
  check_queries(pg, queries);
  check_schedule(schedule, k);
  const size_t n = queries.shape(0);
  const float* scale = per_query(price_scale, n);
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  auto stop = zeros<int32_t>({n});
  auto final_list = zeros<int32_t>({n});
  auto work = zeros<uint32_t>({n, 2});
  {
    py::gil_scoped_release release;
    search_batch(pg.g, queries.data(), n, schedule, policy.get(), k,
                 default_threads(threads), ids.mutable_data(), dists.mutable_data(),
                 stop.mutable_data(), final_list.mutable_data(), work.mutable_data(),
                 scale);
  }
  return py::dict(py::arg("ids") = ids, py::arg("dists") = dists,
                  py::arg("stop_stage") = stop, py::arg("final_list") = final_list,
                  py::arg("work") = work);
}

void check_trace(const Array<float>& feats, const Array<uint32_t>& work) {
  if (feats.ndim() != 3 || feats.shape(2) != kNumFeatures || work.ndim() != 3 ||
      work.shape(0) != feats.shape(0) || work.shape(1) != feats.shape(1)) {
    throw std::invalid_argument("feats must be (n, S, F) and work (n, S, 2)");
  }
}

py::array_t<int32_t> replay(const Policy& policy, Array<float> feats,
                            Array<uint32_t> work, std::optional<Array<float>> price_scale) {
  check_trace(feats, work);
  const float* scale = per_query(price_scale, feats.shape(0));
  auto stop = zeros<int32_t>({size_t(feats.shape(0))});
  replay_batch(policy, feats.data(), work.data(), feats.shape(0),
               static_cast<int>(feats.shape(1)), stop.mutable_data(), scale);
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

py::array_t<int32_t> model_calls(const Policy& policy, Array<float> feats,
                                 Array<uint32_t> work,
                                 std::optional<Array<float>> price_scale) {
  check_trace(feats, work);
  const float* scale = per_query(price_scale, feats.shape(0));
  auto calls = zeros<int32_t>({size_t(feats.shape(0))});
  {
    py::gil_scoped_release release;
    model_call_batch(policy, feats.data(), work.data(), feats.shape(0),
                     static_cast<int>(feats.shape(1)), calls.mutable_data(), scale);
  }
  return calls;
}

py::dict serve_requests(const PyGraph& pg, Array<float> queries,
                        Array<int32_t> query_index, Array<double> arrival,
                        std::vector<int> schedule, std::shared_ptr<Policy> policy,
                        size_t k, int workers, float load_gain) {
  check_queries(pg, queries);
  check_schedule(schedule, k);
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
  check_schedule({static_cast<int>(list_size)}, k);
  Scratch scratch(pg.g.n, list_size);
  Searcher searcher(pg.g, scratch, k);
  StepLog log;
  searcher.record_steps(&log);
  searcher.begin(query.data(), false);
  searcher.run_stage(list_size);
  std::vector<NodeId> order;
  for (const Neighbor& e : log.expanded) order.push_back(e.id());
  return order;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Budget Beam search core";
  m.attr("NUM_FEATURES") = static_cast<int>(kNumFeatures);
  m.attr("NUM_EXT") = static_cast<int>(kNumExt);
  m.attr("MAX_K") = static_cast<int>(kMaxK);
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
      .def(py::init(&make_forest), py::arg("feature"), py::arg("threshold"),
           py::arg("left"), py::arg("right"), py::arg("value"), py::arg("nan_left"),
           py::arg("roots"), py::arg("base"), py::arg("map_input") = -1,
           py::arg("map_start") = std::vector<int32_t>{},
           py::arg("map_x") = std::vector<double>{}, py::arg("map_y") = std::vector<double>{})
      .def("predict", [](const Forest& f, Array<float> x) {
        auto out = zeros<double>({size_t(x.shape(0))});
        for (py::ssize_t i = 0; i < x.shape(0); ++i) {
          out.mutable_data()[i] = f.predict(x.data(i, 0));
        }
        return out;
      })
      .def("predict_raw", [](const Forest& f, Array<float> x) {  // the sum, before any map
        auto out = zeros<double>({size_t(x.shape(0))});
        for (py::ssize_t i = 0; i < x.shape(0); ++i) {
          out.mutable_data()[i] = f.raw(x.data(i, 0));
        }
        return out;
      });

  py::class_<Policy, std::shared_ptr<Policy>>(m, "Policy");
  py::class_<BudgetBeamPolicy, Policy, std::shared_ptr<BudgetBeamPolicy>>(
      m, "BudgetBeamPolicy")
      .def(py::init([](std::shared_ptr<Forest> model, std::vector<int> horizons,
                       Array<float> work_mult, float lam, bool jump,
                       float price_growth, int max_stage, bool scale_free) {
             std::vector<float> mult(work_mult.data(),
                                     work_mult.data() + work_mult.size());
             return std::make_shared<BudgetBeamPolicy>(model, horizons, mult, lam, jump,
                                                       price_growth, max_stage, scale_free);
           }),
           py::arg("gain_model"), py::arg("horizons"), py::arg("work_mult"),
           py::arg("lam"), py::arg("jump") = false, py::arg("price_growth") = 1.f,
           py::arg("max_stage") = -1, py::arg("scale_free") = false);
  m.def("scale_free_features", [](Array<float> feats) {
    if (feats.ndim() < 1 || feats.shape(feats.ndim() - 1) != kNumFeatures) {
      throw std::invalid_argument("the last axis must hold the checkpoint features");
    }
    py::array_t<float> out(std::vector<py::ssize_t>(feats.shape(), feats.shape() + feats.ndim()));
    const size_t rows = feats.size() / kNumFeatures;
    for (size_t i = 0; i < rows; ++i) {
      scale_free(feats.data() + i * kNumFeatures, out.mutable_data() + i * kNumFeatures);
    }
    return out;
  });
  py::class_<RecallTargetPolicy, Policy, std::shared_ptr<RecallTargetPolicy>>(
      m, "RecallTargetPolicy")
      .def(py::init<std::shared_ptr<Forest>, float>());
  py::class_<OneShotPolicy, Policy, std::shared_ptr<OneShotPolicy>>(m, "OneShotPolicy")
      .def(py::init<std::shared_ptr<Forest>, std::vector<float>, std::vector<int>, float,
                    bool>(),
           py::arg("need_model"), py::arg("log2_lists"), py::arg("lists"),
           py::arg("offset"), py::arg("plain"));
  py::class_<PatiencePolicy, Policy, std::shared_ptr<PatiencePolicy>>(
      m, "PatiencePolicy")
      .def(py::init<float>());
  py::class_<ContinuePolicy, Policy, std::shared_ptr<ContinuePolicy>>(m, "ContinuePolicy")
      .def(py::init<>());

  m.def("trace", &trace, py::arg("graph"), py::arg("queries"), py::arg("schedule"),
        py::arg("k"), py::arg("threads") = 0, py::arg("ext") = false);
  m.def("ext_names", [] {
    std::vector<std::string> names;
    for (int i = 0; i < kNumExt; ++i) names.emplace_back(ext_name(i));
    return names;
  });
  m.def("search", &search, py::arg("graph"), py::arg("queries"), py::arg("schedule"),
        py::arg("policy"), py::arg("k"), py::arg("threads") = 0,
        py::arg("price_scale") = py::none());
  m.def("replay", &replay, py::arg("policy"), py::arg("feats"), py::arg("work"),
        py::arg("price_scale") = py::none());
  m.def("scores", &scores);
  m.def("model_calls", &model_calls, py::arg("policy"), py::arg("feats"), py::arg("work"),
        py::arg("price_scale") = py::none());
  m.def("serve", &serve_requests, py::arg("graph"), py::arg("queries"),
        py::arg("query_index"), py::arg("arrival"), py::arg("schedule"),
        py::arg("policy"), py::arg("k"), py::arg("workers"),
        py::arg("load_gain") = 0.f);
  m.def("expansion_order", &expansion_order);

  bind_vamana(m);
  bind_disk(m);
  bind_timing(m);
  bind_hnsw(m);
  bind_kernel(m);
  bind_walk(m);
  bind_serve_closed(m);
}
