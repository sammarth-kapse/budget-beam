// Bindings for the app's load test (task B1): the closed-loop server
// (bb/serve_closed.h) and the kernel's distances of returned answers, so recall
// is read from the ids a server returned rather than from the traces.
#include <pybind11/stl.h>

#include <limits>
#include <memory>

#include "bb/distance.h"
#include "bb/parallel.inl"
#include "bb/serve_closed.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

namespace {

void check_index(const PyGraph& pg, const Array<float>& queries,
                 const Array<int32_t>& query_index) {
  check_queries(pg, queries);
  if (query_index.ndim() != 1) throw std::invalid_argument("query_index must be 1-D");
  for (py::ssize_t i = 0; i < query_index.shape(0); ++i) {
    const int32_t q = query_index.data()[i];
    if (q < 0 || q >= queries.shape(0)) throw std::invalid_argument("query index out of range");
  }
}

py::dict serve_closed_py(const PyGraph& pg, Array<float> queries, Array<int32_t> query_index,
                         std::vector<int> schedule, std::shared_ptr<Policy> policy, size_t k,
                         int workers, int clients, float load_gain, double seconds) {
  check_index(pg, queries, query_index);
  check_schedule(schedule, k);
  if (workers < 1 || clients < 1) throw std::invalid_argument("workers and clients >= 1");
  const size_t n = query_index.shape(0);
  auto send = zeros<double>({n});
  auto start = zeros<double>({n});
  auto finish = zeros<double>({n});
  auto client = zeros<int32_t>({n});
  auto stop = zeros<int32_t>({n});
  auto final_list = zeros<int32_t>({n});
  auto work = zeros<uint32_t>({n, 2});
  auto ids = zeros<int32_t>({n, k});
  auto dists = zeros<float>({n, k});
  const ClosedOutput out{send.mutable_data(),  start.mutable_data(),  finish.mutable_data(),
                         client.mutable_data(), stop.mutable_data(), final_list.mutable_data(),
                         work.mutable_data(),   ids.mutable_data(),   dists.mutable_data()};
  size_t sent;
  {
    py::gil_scoped_release release;
    sent = serve_closed(pg.g, queries.data(), query_index.data(), n, schedule, policy.get(),
                        k, ClosedConfig{workers, clients, load_gain, seconds}, out);
  }
  return py::dict(py::arg("send") = send, py::arg("start") = start,
                  py::arg("finish") = finish, py::arg("client") = client,
                  py::arg("stop_stage") = stop, py::arg("final_list") = final_list,
                  py::arg("work") = work, py::arg("ids") = ids, py::arg("dists") = dists,
                  py::arg("n_sent") = sent);
}

// The kernel's squared L2 from queries[query_index[i]] to each returned id
// (inf where an id is -1): the distances the search itself computed.
py::array_t<float> answer_distances(const PyGraph& pg, Array<float> queries,
                                    Array<int32_t> query_index, Array<int32_t> ids,
                                    int threads) {
  check_index(pg, queries, query_index);
  if (ids.ndim() != 2 || ids.shape(0) != query_index.shape(0)) {
    throw std::invalid_argument("ids must be (n_requests, k)");
  }
  const size_t n = ids.shape(0), k = ids.shape(1), dim = pg.g.dim;
  for (py::ssize_t i = 0; i < ids.size(); ++i) {
    const int32_t id = ids.data()[i];
    if (id < -1 || id >= static_cast<int64_t>(pg.g.n)) {
      throw std::invalid_argument("id out of range");
    }
  }
  auto out = zeros<float>({n, k});
  float* d = out.mutable_data();
  {
    py::gil_scoped_release release;
    parallel_for(n, threads, [&](size_t i, int) {
      const float* q = queries.data() + size_t(query_index.data()[i]) * dim;
      for (size_t j = 0; j < k; ++j) {
        const int32_t id = ids.data()[i * k + j];
        d[i * k + j] = id < 0 ? std::numeric_limits<float>::infinity()
                              : l2sq(q, pg.g.vectors + size_t(id) * dim, dim);
      }
    });
  }
  return out;
}

}  // namespace

void bind_serve_closed(py::module_& m) {
  m.def("serve_closed", &serve_closed_py, py::arg("graph"), py::arg("queries"),
        py::arg("query_index"), py::arg("schedule"), py::arg("policy"), py::arg("k"),
        py::arg("workers"), py::arg("clients"), py::arg("load_gain") = 0.f,
        py::arg("seconds") = 0.0);
  m.def("answer_distances", &answer_distances, py::arg("graph"), py::arg("queries"),
        py::arg("query_index"), py::arg("ids"), py::arg("threads") = 1);
}
