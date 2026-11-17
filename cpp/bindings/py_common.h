// Types shared by the binding files.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bb/common.h"
#include "bb/graph.h"

namespace bb_py {

namespace py = pybind11;

template <typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
py::array_t<T> zeros(std::initializer_list<size_t> shape) {
  return py::array_t<T>(std::vector<py::ssize_t>(shape.begin(), shape.end()));
}

// Keeps the NumPy buffers alive for as long as the C++ view is in use.
struct PyGraph {
  bb::Graph g;
  Array<float> vectors;
  Array<int32_t> adj;
  Array<int64_t> up_ptr;
  Array<int32_t> up_nb;
};

inline void check_queries(const PyGraph& pg, const Array<float>& q) {
  if (q.ndim() != 2 || static_cast<size_t>(q.shape(1)) != pg.g.dim) {
    throw std::invalid_argument("queries must be (n, dim) with the graph's dim");
  }
}

// The searcher's top-k lives in fixed arrays of kMaxK, checked only by an
// assert, which a Release build drops: every entry point checks k here.
inline void check_k(size_t k) {
  if (k < 1 || k > bb::kMaxK) {
    throw std::invalid_argument("k must be between 1 and " + std::to_string(bb::kMaxK));
  }
}

// A list size below k cannot hold k results.
inline void check_schedule(const std::vector<int>& schedule, size_t k) {
  check_k(k);
  if (schedule.empty()) throw std::invalid_argument("the schedule is empty");
  for (const int list : schedule) {
    if (list < 0 || static_cast<size_t>(list) < k) {
      throw std::invalid_argument("every list size in the schedule must be at least k");
    }
  }
}

}  // namespace bb_py
