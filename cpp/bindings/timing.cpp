// Python bindings for timed passes and list curves.
#include <pybind11/stl.h>

#include <algorithm>
#include <thread>

#include "bb/list_curves.h"
#include "bb/runner.h"
#include "bb/timed_search.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

namespace {

// Holds the graph alive for as long as the timed search uses it.
struct PyTimedSearch {
  PyTimedSearch(std::shared_ptr<PyGraph> graph, size_t k, size_t max_list)
      : graph(std::move(graph)), search(this->graph->g, checked_k(k), max_list), k(k) {}
  static size_t checked_k(size_t k) {
    check_k(k);
    return k;
  }
  std::shared_ptr<PyGraph> graph;
  TimedSearch search;
  size_t k;
};

py::dict run_pass(PyTimedSearch& ts, Array<float> queries, std::vector<int> schedule,
                  std::shared_ptr<Policy> policy) {
  check_queries(*ts.graph, queries);
  check_schedule(schedule, ts.k);
  const size_t n = queries.shape(0), k = ts.k;
  auto seconds = zeros<double>({n});
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  auto stop = zeros<int32_t>({n});
  auto final_list = zeros<int32_t>({n});
  auto work = zeros<uint32_t>({n, 2});
  auto checks = zeros<int32_t>({n});
  {
    py::gil_scoped_release release;
    ts.search.run_pass(queries.data(), n, TimedRun{schedule, policy.get()},
                       seconds.mutable_data(), ids.mutable_data(), dists.mutable_data(),
                       stop.mutable_data(), final_list.mutable_data(), work.mutable_data(),
                       checks.mutable_data());
  }
  return py::dict(py::arg("seconds") = seconds, py::arg("ids") = ids,
                  py::arg("dists") = dists, py::arg("stop_stage") = stop,
                  py::arg("final_list") = final_list, py::arg("work") = work,
                  py::arg("n_checks") = checks);
}

py::dict run_pass_each(PyTimedSearch& ts, Array<float> queries,
                       std::vector<std::vector<int>> schedules,
                       std::shared_ptr<Policy> policy) {
  check_queries(*ts.graph, queries);
  const size_t n = queries.shape(0), k = ts.k;
  if (schedules.size() != n) throw std::invalid_argument("one schedule per query");
  for (const auto& schedule : schedules) check_schedule(schedule, k);
  auto seconds = zeros<double>({n});
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  auto stop = zeros<int32_t>({n});
  auto final_list = zeros<int32_t>({n});
  auto work = zeros<uint32_t>({n, 2});
  auto checks = zeros<int32_t>({n});
  {
    py::gil_scoped_release release;
    ts.search.run_pass_each(queries.data(), n, schedules, policy.get(),
                            seconds.mutable_data(), ids.mutable_data(), dists.mutable_data(),
                            stop.mutable_data(), final_list.mutable_data(),
                            work.mutable_data(), checks.mutable_data());
  }
  return py::dict(py::arg("seconds") = seconds, py::arg("ids") = ids,
                  py::arg("dists") = dists, py::arg("stop_stage") = stop,
                  py::arg("final_list") = final_list, py::arg("work") = work,
                  py::arg("n_checks") = checks);
}

py::dict run_instrumented(PyTimedSearch& ts, Array<float> queries, std::vector<int> schedule,
                          std::shared_ptr<Policy> policy) {
  check_queries(*ts.graph, queries);
  check_schedule(schedule, ts.k);
  const size_t n = queries.shape(0);
  auto seconds = zeros<double>({n});
  auto feature_s = zeros<double>({n});
  auto policy_s = zeros<double>({n});
  auto calls = zeros<int32_t>({n});
  auto final_list = zeros<int32_t>({n});
  auto work = zeros<uint32_t>({n, 2});
  auto checks = zeros<int32_t>({n});
  {
    py::gil_scoped_release release;
    ts.search.run_instrumented_pass(queries.data(), n, TimedRun{schedule, policy.get()},
                                    seconds.mutable_data(), feature_s.mutable_data(),
                                    policy_s.mutable_data(), calls.mutable_data(),
                                    final_list.mutable_data(), work.mutable_data(),
                                    checks.mutable_data());
  }
  return py::dict(py::arg("seconds") = seconds, py::arg("feature_s") = feature_s,
                  py::arg("policy_s") = policy_s, py::arg("model_calls") = calls,
                  py::arg("final_list") = final_list, py::arg("work") = work,
                  py::arg("n_checks") = checks);
}

py::dict run_stages(PyTimedSearch& ts, Array<float> query, std::vector<int> schedule,
                    std::shared_ptr<Policy> policy) {
  check_queries(*ts.graph, query);
  check_schedule(schedule, ts.k);
  if (query.shape(0) != 1) throw std::invalid_argument("one query, shape (1, dim)");
  QueryResult r;
  QueryProbe probe;
  StageProbe stages;
  double seconds = 0;
  {
    py::gil_scoped_release release;
    seconds = ts.search.run_instrumented_stages(query.data(), TimedRun{schedule, policy.get()},
                                                r, probe, stages);
  }
  const size_t m = stages.stage.size();
  auto stage = zeros<int32_t>({m});
  auto stage_s = zeros<double>({m});
  auto stage_work = zeros<uint32_t>({m, 2});
  for (size_t j = 0; j < m; ++j) {
    stage.mutable_data()[j] = stages.stage[j];
    stage_s.mutable_data()[j] = stages.seconds[j];
    stage_work.mutable_data()[2 * j] = stages.work[j].ndist;
    stage_work.mutable_data()[2 * j + 1] = stages.work[j].nexp;
  }
  return py::dict(py::arg("seconds") = seconds, py::arg("stage") = stage,
                  py::arg("stage_seconds") = stage_s, py::arg("stage_work") = stage_work,
                  py::arg("stop_stage") = r.stop_stage, py::arg("final_list") = r.final_list,
                  py::arg("ndist") = r.work.ndist, py::arg("nexp") = r.work.nexp,
                  py::arg("n_checks") = r.n_checks, py::arg("model_calls") = probe.model_calls,
                  py::arg("feature_s") = probe.feature_s, py::arg("policy_s") = probe.policy_s);
}

py::dict curves(const PyGraph& pg, Array<float> queries, Array<float> limits, size_t k,
                size_t max_list, int threads) {
  check_queries(pg, queries);
  check_k(k);
  const size_t n = queries.shape(0);
  if (static_cast<size_t>(limits.size()) != n) {
    throw std::invalid_argument("one limit per query");
  }
  if (max_list < k) throw std::invalid_argument("max_list must be at least k");
  auto ndist = zeros<uint32_t>({n, max_list + 1});
  auto nexp = zeros<uint32_t>({n, max_list + 1});
  auto hits = zeros<uint8_t>({n, max_list + 1});
  std::fill(ndist.mutable_data(), ndist.mutable_data() + ndist.size(), 0u);
  std::fill(nexp.mutable_data(), nexp.mutable_data() + nexp.size(), 0u);
  std::fill(hits.mutable_data(), hits.mutable_data() + hits.size(), uint8_t{0});
  const int workers = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
  {
    py::gil_scoped_release release;
    list_curves(pg.g, queries.data(), limits.data(), n, k, max_list, workers,
                ndist.mutable_data(), nexp.mutable_data(), hits.mutable_data());
  }
  return py::dict(py::arg("ndist") = ndist, py::arg("nexp") = nexp, py::arg("hits") = hits);
}

}  // namespace

void bind_timing(py::module_& m) {
  py::class_<PyTimedSearch>(m, "TimedSearch")
      .def(py::init<std::shared_ptr<PyGraph>, size_t, size_t>(), py::arg("graph"),
           py::arg("k"), py::arg("max_list"))
      .def("run_pass", &run_pass, py::arg("queries"), py::arg("schedule"),
           py::arg("policy"))
      .def("run_pass_each", &run_pass_each, py::arg("queries"), py::arg("schedules"),
           py::arg("policy"))
      .def("run_instrumented_pass", &run_instrumented, py::arg("queries"),
           py::arg("schedule"), py::arg("policy"))
      .def("run_instrumented_stages", &run_stages, py::arg("query"), py::arg("schedule"),
           py::arg("policy"));
  m.def("list_curves", &curves, py::arg("graph"), py::arg("queries"), py::arg("limits"),
        py::arg("k"), py::arg("max_list"), py::arg("threads") = 0);
}
