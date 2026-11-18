// Python bindings for testing kernel parts on their own: which distance code
// was compiled, its distances, and the pile (bb/pile.h).
#include <pybind11/stl.h>

#include <utility>
#include <vector>

#include "bb/distance.h"
#include "bb/pile.h"
#include "bb/pile_eager.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

namespace {

template <class P>
void bind_pile(py::module_& m, const char* name) {
  py::class_<P>(m, name)
      .def(py::init<>())
      .def("add", [](P& p, float dist, NodeId node) { p.add(Neighbor{dist, node}); })
      .def("take", [](P& p, size_t n) {
        std::vector<Neighbor> out;
        p.take(n, out);
        std::vector<std::pair<float, NodeId>> pairs;
        for (const Neighbor& x : out) pairs.emplace_back(x.dist, x.node);
        return pairs;
      })
      .def("count_within", &P::count_within)
      .def("clear", &P::clear)
      .def("__len__", &P::size);
}

}  // namespace

void bind_kernel(py::module_& m) {
#ifdef BB_L2_NEON
  m.attr("L2_KERNEL") = "neon";
#else
  m.attr("L2_KERNEL") = "portable";
#endif
  // The kernel's own squared L2 from one query to each given row (tests count
  // against it, so a band edge sees the distances the search saw).
  m.def("kernel_distances", [](Array<float> query, Array<float> vectors,
                               Array<int64_t> rows) {
    if (query.ndim() != 1 || vectors.ndim() != 2 || vectors.shape(1) != query.shape(0)) {
      throw std::invalid_argument("query must be (dim,) and vectors (n, dim)");
    }
    const size_t dim = query.shape(0);
    auto out = zeros<float>({size_t(rows.shape(0))});
    for (py::ssize_t i = 0; i < rows.shape(0); ++i) {
      const int64_t r = rows.data()[i];
      if (r < 0 || r >= vectors.shape(0)) throw std::invalid_argument("row out of range");
      out.mutable_data()[i] = l2sq(query.data(), vectors.data() + r * dim, dim);
    }
    return out;
  });
  bind_pile<Pile>(m, "Pile");
  bind_pile<EagerPile>(m, "EagerPile");  // the pre-IMP-O2 pile, for tests
}
