// Binding for one query's search walk (bb/walk.h), the app's Live Search view.
#include <pybind11/stl.h>

#include <memory>

#include "bb/walk.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

namespace {

template <typename T, typename U>
py::array_t<T> to_array(const std::vector<U>& v) {
  auto out = zeros<T>({v.size()});
  for (size_t i = 0; i < v.size(); ++i) out.mutable_data()[i] = static_cast<T>(v[i]);
  return out;
}

py::dict walk(const PyGraph& pg, Array<float> query, std::vector<int> schedule,
              std::shared_ptr<Policy> policy, size_t k, float limit, float price_scale) {
  if (static_cast<size_t>(query.size()) != pg.g.dim) {
    throw std::invalid_argument("one query with the graph's dim");
  }
  check_schedule(schedule, k);
  Walk w;
  {
    py::gil_scoped_release release;
    w = walk_query(pg.g, query.data(), schedule, policy.get(), k, limit, price_scale);
  }
  const size_t steps = w.log.expanded.size();
  auto ids = zeros<int32_t>({steps});
  auto dists = zeros<float>({steps});
  for (size_t t = 0; t < steps; ++t) {
    ids.mutable_data()[t] = static_cast<int32_t>(w.log.expanded[t].id());
    dists.mutable_data()[t] = w.log.expanded[t].dist;
  }
  auto work = zeros<uint32_t>({2});
  work.mutable_data()[0] = w.result.work.ndist;
  work.mutable_data()[1] = w.result.work.nexp;
  return py::dict(py::arg("ids") = to_array<int32_t>(w.ids),
                  py::arg("dists") = to_array<float>(w.dists),
                  py::arg("stop_stage") = w.result.stop_stage,
                  py::arg("final_list") = w.result.final_list, py::arg("work") = work,
                  py::arg("n_checks") = w.result.n_checks,
                  py::arg("expanded_ids") = ids, py::arg("expanded_dists") = dists,
                  py::arg("ndist") = to_array<uint32_t>(w.log.ndist),
                  py::arg("hits") = to_array<uint8_t>(w.log.hits),
                  py::arg("stage") = to_array<int32_t>(w.stage),
                  py::arg("stage_end") = to_array<int32_t>(w.stage_end));
}

}  // namespace

void bind_walk(py::module_& m) {
  m.attr("WALK_FINISH_STAGE") = static_cast<int>(kFinishStage);
  m.def("walk", &walk, py::arg("graph"), py::arg("query"), py::arg("schedule"),
        py::arg("policy"), py::arg("k"), py::arg("limit"), py::arg("price_scale") = 1.f,
        "One query searched as `search` does, with every expansion logged: its node, "
        "distance, the distances and top-k hits so far (ndist / hits hold one more "
        "entry, the state before the first expansion), the stage that made it "
        "(WALK_FINISH_STAGE for a one-shot finish) and each stage's end.");
}
