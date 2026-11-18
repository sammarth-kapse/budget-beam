// Python bindings for the pile microbenchmark (bb/pile_bench.h).
#include <pybind11/stl.h>

#include <map>

#include "bb/pile_bench.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

namespace {

template <typename T>
py::array_t<T> to_array(const std::vector<T>& v) {
  py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
  std::copy(v.begin(), v.end(), a.mutable_data());
  return a;
}

ReplayMode mode_of(const std::string& name) {
  static const std::map<std::string, ReplayMode> modes = {
      {"adds", ReplayMode::kAdds}, {"adds_seals", ReplayMode::kAddsSeals},
      {"full", ReplayMode::kFull}, {"full_counts", ReplayMode::kFullCounts}};
  const auto it = modes.find(name);
  if (it == modes.end()) throw std::invalid_argument("unknown replay mode " + name);
  return it->second;
}

PileKind kind_of(const std::string& name) {
  if (name == "current") return PileKind::kCurrent;
  if (name == "eager") return PileKind::kEager;
  throw std::invalid_argument("pile must be 'current' or 'eager'");
}

std::shared_ptr<PileLog> log_ops(const PyGraph& pg, Array<float> queries,
                                 std::vector<std::vector<int>> schedules, size_t k,
                                 bool keep_pile_always) {
  check_queries(pg, queries);
  const size_t n = queries.shape(0);
  if (schedules.size() != n) throw std::invalid_argument("one schedule per query");
  for (const auto& s : schedules) check_schedule(s, k);
  auto log = std::make_shared<PileLog>();
  {
    py::gil_scoped_release release;
    log_pile_ops(pg.g, queries.data(), n, schedules, k, keep_pile_always, *log);
  }
  return log;
}

}  // namespace

void bind_pile_bench(py::module_& m) {
  py::class_<PileLog, std::shared_ptr<PileLog>>(m, "PileLog")
      .def_property_readonly("query_end", [](const PileLog& l) { return to_array(l.query_end); })
      .def_property_readonly("take_n", [](const PileLog& l) { return to_array(l.take_n); })
      .def_property_readonly("add_end", [](const PileLog& l) { return to_array(l.add_end); })
      .def_property_readonly("count_limit",
                             [](const PileLog& l) { return to_array(l.count_limit); })
      .def_property_readonly("keys", [](const PileLog& l) { return to_array(l.keys); })
      .def_property_readonly("taken_end",
                             [](const PileLog& l) { return to_array(l.taken_end); })
      .def_property_readonly("taken", [](const PileLog& l) { return to_array(l.taken); });
  m.def("pile_log", &log_ops, py::arg("graph"), py::arg("queries"), py::arg("schedules"),
        py::arg("k"), py::arg("keep_pile_always"));
  m.def("pile_replay", [](const PileLog& log, const std::string& mode, const std::string& pile) {
    uint64_t checksum = 0;
    double seconds;
    {
      py::gil_scoped_release release;
      seconds = replay_pile(log, mode_of(mode), kind_of(pile), checksum);
    }
    return py::make_tuple(seconds, checksum);
  }, py::arg("log"), py::arg("mode"), py::arg("pile"));
  m.def("pile_replay_check", [](const PileLog& log, const std::string& pile) {
    std::vector<uint32_t> counts;
    const bool same = replay_matches_log(log, kind_of(pile), counts);
    return py::make_tuple(same, to_array(counts));
  }, py::arg("log"), py::arg("pile"));
}
