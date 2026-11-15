// Python bindings for testing kernel parts on their own: which distance code
// was compiled, and the pile (bb/pile.h).
#include <pybind11/stl.h>

#include <utility>
#include <vector>

#include "bb/distance.h"
#include "bb/pile.h"
#include "py_common.h"

using namespace bb;
using namespace bb_py;

void bind_kernel(py::module_& m) {
#ifdef BB_L2_NEON
  m.attr("L2_KERNEL") = "neon";
#else
  m.attr("L2_KERNEL") = "portable";
#endif
  py::class_<Pile>(m, "Pile")
      .def(py::init<>())
      .def("add", [](Pile& p, float dist, NodeId node) { p.add(Neighbor{dist, node}); })
      .def("take", [](Pile& p, size_t n) {
        std::vector<Neighbor> out;
        p.take(n, out);
        std::vector<std::pair<float, NodeId>> pairs;
        for (const Neighbor& x : out) pairs.emplace_back(x.dist, x.node);
        return pairs;
      })
      .def("count_within", &Pile::count_within)
      .def("clear", &Pile::clear)
      .def("__len__", &Pile::size);
}
