// Types shared by the binding files.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <vector>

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

}  // namespace bb_py
