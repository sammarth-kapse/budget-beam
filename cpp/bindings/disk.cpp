// Python bindings for the uncached SSD reader and the SSD search (task K1-a).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <memory>

#include "bb/policy.h"
#include "bb/ssd_reader.h"
#include "bb/ssd_timed_search.h"
#include "py_common.h"

namespace py = pybind11;
using namespace bb;
using namespace bb_py;

namespace {

// Seconds per read (queue depth 1) and a checksum of the bytes read.
py::tuple timed_reads(const std::string& path, std::vector<uint64_t> offsets, size_t block) {
  py::array_t<double> seconds(offsets.size());
  uint64_t checksum = 0;
  {
    py::gil_scoped_release release;
    SsdReader reader(path, block);
    checksum = reader.timed_reads(offsets, seconds.mutable_data());
  }
  return py::make_tuple(seconds, checksum);
}

// `nbytes` at `offset` in one uncached read (block-aligned buffer), as uint8.
// The node file's writer reads it back with this, so its check fills no cache.
py::array_t<uint8_t> read_uncached(const std::string& path, uint64_t offset, size_t nbytes,
                                   size_t block) {
  auto out = zeros<uint8_t>({nbytes});
  {
    py::gil_scoped_release release;
    SsdReader reader(path, block, nbytes);
    const void* data = reader.read(offset, nbytes);
    std::memcpy(out.mutable_data(), data, nbytes);
  }
  return out;
}

// Holds the graph alive for as long as the SSD search uses its vectors.
struct PySsdTimedSearch {
  PySsdTimedSearch(std::shared_ptr<PyGraph> graph, const std::string& path, size_t k,
                   size_t max_list, size_t block)
      : graph(std::move(graph)), search(this->graph->g, path, checked_k(k), max_list, block),
        k(k) {}
  static size_t checked_k(size_t k) {
    check_k(k);
    return k;
  }
  std::shared_ptr<PyGraph> graph;
  SsdTimedSearch search;
  size_t k;
};

py::dict run_pass(PySsdTimedSearch& ts, Array<float> queries, std::vector<int> schedule,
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

py::dict run_instrumented(PySsdTimedSearch& ts, Array<float> queries,
                          std::vector<int> schedule, std::shared_ptr<Policy> policy) {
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

// Node v's record as an expansion parses it: (vector, neighbour ids).
py::tuple read_node(PySsdTimedSearch& ts, size_t v) {
  if (v >= ts.graph->g.n) throw std::invalid_argument("node id past the graph");
  const NodeLayout& layout = ts.search.layout();
  const void* record = ts.search.read_record(static_cast<NodeId>(v));
  const uint32_t count = layout.count(record);
  if (count > layout.degree) throw std::runtime_error("record holds more ids than the degree");
  auto vec = zeros<float>({layout.dim});
  auto ids = zeros<uint32_t>({count});
  std::copy(layout.vec(record), layout.vec(record) + layout.dim, vec.mutable_data());
  std::copy(layout.ids(record), layout.ids(record) + count, ids.mutable_data());
  return py::make_tuple(vec, ids);
}

}  // namespace

void bind_disk(py::module_& m) {
  m.def("timed_reads", &timed_reads, py::arg("path"), py::arg("offsets"),
        py::arg("block") = 4096);
  m.def("read_uncached", &read_uncached, py::arg("path"), py::arg("offset"),
        py::arg("nbytes"), py::arg("block") = 4096);
  py::class_<PySsdTimedSearch>(m, "SsdTimedSearch")
      .def(py::init<std::shared_ptr<PyGraph>, const std::string&, size_t, size_t, size_t>(),
           py::arg("graph"), py::arg("path"), py::arg("k"), py::arg("max_list"),
           py::arg("block") = 4096)
      .def("run_pass", &run_pass, py::arg("queries"), py::arg("schedule"),
           py::arg("policy"))
      .def("run_instrumented_pass", &run_instrumented, py::arg("queries"),
           py::arg("schedule"), py::arg("policy"))
      .def("read_node", &read_node, py::arg("node"))
      .def_property_readonly("sectors_per_node",
                             [](PySsdTimedSearch& ts) { return ts.search.layout().sectors(); })
      .def_property_readonly("record_stride",
                             [](PySsdTimedSearch& ts) { return ts.search.layout().stride(); })
      .def_property_readonly("file_bytes",
                             [](PySsdTimedSearch& ts) { return ts.search.file_bytes(); });
}
